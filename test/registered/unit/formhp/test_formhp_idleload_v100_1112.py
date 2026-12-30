# SPDX-License-Identifier: Apache-2.0
"""formhp-idleloop-1112 -- the arm/body split of the V100 round graphs (a GEMM must never run without an arrived window).

The HOT graph runs layer 0's ARMED wait and every layer's expert pass in ONE graph, so every soft exit of the armed wait (rows / chunks / ctrl / stop)
leaves the remaining layers running over zeros -- layers_per_round expert GEMMs although no window arrived. The split captures TWO graphs per bucket:
``arm_graphs[R]`` (armed layer-0 wait + snapshot) and ``body_graphs[R]`` (plain layer-0 wait re-reading the same unconsumed request + decode_into + put
+ snapshot). COLD rounds -- boot, or an idle stretch over FLLIPER_V100_COLD_AFTER_S since the last served round (default 0.25 s) -- replay arm, read the
verdict at the round edge, and take the body ONLY after layer 0 started; a decline never reaches the body. HOT = today's single-graph replay.
Event-driven end of every wait (``_wait_round`` unchanged); the round edge is state, no timer, no poll. Default ON;
FLLIPER_V100_COLD_SPLIT=0/off/false/no = the old single graph.

Same scaffold as test_formhp_v100eager_1109: the REAL ``V100Peer._serve_loop`` driven by a scripted device. Each test's docstring names the MUTANT
that turns it red. The mutants were not executed by this file's author; they are listed to make the checks falsifiable.
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MOE = os.path.join(HERE, "..", "..", "..", "..", "python", "flliper", "srt", "layers", "moe")


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(MOE, fn))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


P = _load("formhp_v100_peer_idleload1112", "formhp_v100_peer.py")

ST_HDR = 5
SOFT_REASON, SOFT_ROWS, SOFT_CHUNKS, SOFT_CTRL, SOFT_STOP = 0xE1, 1, 2, 3, 4
DRY = 9 << 56


def _soft(code):
    return (SOFT_REASON << 56) | (code << 48) | 7


class _Graph:
    """Counts replays; a capture-side replay leaves the dry abort word in the hs mirror (the check inside ``_capture`` reads it)."""

    def __init__(self, hs=None):
        self.n = 0
        self.hs = hs

    def replay(self):
        self.n += 1
        if self.hs is not None:
            self.hs[1] = DRY

    def pool(self):
        return self


class _Ev:
    def __init__(self, *a, **k):
        pass

    def record(self, s):
        pass


class _Clock:
    """A deterministic perf_counter for the round edge (mutant check: the hot/cold edge must compare against ``t_last_served``)."""

    def __init__(self, step=0.05, start=1.0):
        self.step, self.t = step, start

    def pc(self):
        self.t += self.step
        return self.t


def _peer(monkeypatch, script, graphs=(8,), clk=None):
    """A V100Peer with just what ``_serve_loop`` touches. ``script`` = per WAIT the device's verdict (arm wait / body wait / hot round each one entry):
    None = layer 0 passed and the round completed -- it also sets the started word (words[1] = round + 1), else
    ``(code, hdr_rows, n_chunks)`` = the ARMED layer-0 wait declined softly."""
    monkeypatch.setattr(torch.cuda, "stream", lambda s=None: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(P, "write_json_atomic", lambda *a, **k: None)
    p = object.__new__(P.V100Peer)
    K = types.SimpleNamespace(soft_reason=SOFT_REASON, soft_rows=SOFT_ROWS, soft_chunks=SOFT_CHUNKS, soft_ctrl=SOFT_CTRL, soft_stop=SOFT_STOP,
                              st_hdr=ST_HDR, idle_ctrl_event=None, K={"FORMHP_PEER_IDLE_CTRL_MAGIC": 1})
    p.K = K
    p.rank, p.seat, p.prefill, p.shm_dir = 3, 1, False, "/nonexistent"
    _mdr = max(graphs)
    p.g = types.SimpleNamespace(max_decode_rows=_mdr, is_prefill=lambda rows, n, _m=_mdr: int(n) > 1 or int(rows) > _m)
    p.pfg = None
    p.reply = {}
    p.board = types.SimpleNamespace(set_state=lambda *a, **k: None)
    p.graphs = {r: _Graph() for r in graphs}
    p.arm_graphs = {r: _Graph() for r in graphs}
    p.body_graphs = {r: _Graph() for r in graphs}
    p.stream = None
    p.d_state = [torch.zeros(1), torch.zeros(1)]
    p.arm_h = [0, 0, 0]
    p.arm = types.SimpleNamespace(copy_=lambda *a, **k: None)
    p.ctl = {"inbox_flag": 0, "inbox_header": 0}
    p.win = types.SimpleNamespace(read_u32=lambda off: 0)      # the inbox flag of before: no control record waits
    p.words_np = np.zeros(4, dtype=np.int64)
    p.hs_np = np.zeros(16, dtype=np.uint64)
    p.rclk, p.trace, p.h_trace = None, None, None
    p._t_done_prev = 0.0
    p._rt_buf = []
    p.cb, p.n_applied = 0, 0
    p.stats = {"rounds": 0, "graph_rounds": 0, "eager_rounds": 0, "soft": {}, "eager_rows_gt_buckets": 0, "eager_rows_max": 0, "eager_soft": 0,
               "prefill_passes": 0}
    p.eager_calls = []
    it = iter(script)
    p._ack_stage = lambda: None
    p._stop_reason = lambda: None
    p._apply_control = lambda round_no=None: 0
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
        if v == "defect":   # review 11.12. hint 4: the arm ended with NO abort word and WITHOUT the started word (impossible for the real kernel)
            p.hs_np[1] = 0
            p.hs_np[ST_HDR] = 0
            p.words_np[1] = 0
            return None
        if v is None:
            p.hs_np[1] = 0
            p.hs_np[ST_HDR] = 0
            p.words_np[1] = round_no + 1   # started word of the passed armed layer-0 wait
        else:
            code, hdr_rows, n_chunks = v
            p.hs_np[1] = _soft(code)
            p.hs_np[3] = hdr_rows
            p.hs_np[ST_HDR] = n_chunks
        return None

    p._wait_round = wait_round
    if clk is not None:
        monkeypatch.setattr(P, "time", types.SimpleNamespace(perf_counter=clk.pc, time_ns=lambda: 0, monotonic=clk.pc))
    return p


# ------------------------------------------------------------------------------------------------------------------------------ (1) the edge
def test_1_choose_round_mode_matrix():
    """The pure edge function: cold ONLY with split on + graphs present + idle OVER the threshold; boot (t_last_served == 0) is cold; the exact
    threshold is NOT cold (strict >). MUTANT: the edge ignoring t_last_served -> a round right after the last served one turns cold -> the two
    "hot" rows of the matrix go red. MUTANT: Schalter-Vorgabe AUS -> the boot row (split_on=True from the default) is a fixed True here, so the
    default itself is pinned by test_2 with no environment set."""
    f = P.choose_round_mode
    assert f(10.0, 9.9, 0.25, True, True) == "hot"            # recent round -> hot
    assert f(10.0, 9.0, 0.25, True, True) == "cold"           # idle over the threshold -> cold
    assert f(10.0, 9.75, 0.25, True, True) == "hot"           # exactly the threshold -> hot (strict >)
    assert f(10.0, 0.0, 0.25, True, True) == "cold"           # boot -> cold
    assert f(10.0, 9.0, 0.25, False, True) == "hot"           # switch off -> hot
    assert f(10.0, 9.0, 0.25, True, False) == "hot"           # no split graphs -> hot
    assert P.cold_after_s.__doc__ is not None                 # the switches are documented on the module


def test_1b_cold_after_s_falls_back_on_invalid_values():
    """Invalid env values fall back to 0.25 (never a crash, never 0). MUTANT: int()/no fallback -> "" raises -> red."""
    os.environ["FLLIPER_V100_COLD_AFTER_S"] = ""
    assert P.cold_after_s() == 0.25
    os.environ["FLLIPER_V100_COLD_AFTER_S"] = "0.5"
    assert P.cold_after_s() == 0.5
    os.environ.pop("FLLIPER_V100_COLD_AFTER_S", None)


# ------------------------------------------------------------------------------------------------------------------------------ (2) cold round
def test_2_boot_round_is_cold_and_started_runs_arm_then_body(monkeypatch):
    """Boot (t_last_served == 0) -> cold: the arm graph replays, layer 0 passes (started word set) -> the BODY graph replays, the round counts once.
    The next round within the idle window is HOT (graphs[rows] only). MUTANT "heisser Pfad nimmt arm/body": graphs[8].n would be 2 and the count
    checks below fail. MUTANT "Schalter-Vorgabe AUS": the boot round would replay only graphs -> arm.n == 0 -> red. MUTANT "Body-Replay trotz
    Decline": covered by test_3. The IDLELOAD line rides the FIRST cold event with split=on."""
    monkeypatch.delenv("FLLIPER_V100_COLD_SPLIT", raising=False)
    monkeypatch.delenv("FLLIPER_V100_COLD_AFTER_S", raising=False)
    lines = []
    monkeypatch.setattr(P, "log", lambda s: lines.append(s))
    clk = _Clock()
    p = _peer(monkeypatch, [None, None, None], graphs=(8,), clk=clk)   # round 1: arm + body; round 2: hot; then the script ends
    assert P.V100Peer._serve_loop(p) == "script end"
    assert p.arm_graphs[8].n == 1 and p.body_graphs[8].n == 1, (p.arm_graphs[8].n, p.body_graphs[8].n)
    assert p.graphs[8].n == 2          # the stop is noticed AFTER the wait: the round that already ran replays once more (hot path: replay before stop-check)
    s = p.stats
    assert s["rounds"] == 2 and s["graph_rounds"] == 2, s           # the cold round counts as one served round, like the hot one
    assert s.get("cold_rounds", 0) == 1 and s.get("cold_declines", 0) == 0, s
    idl = [x for x in lines if x.startswith("V100-IDLELOAD")]
    assert len(idl) == 1 and "cold_rounds=1 declines=0 split=on" in idl[0] and "rank=3" in idl[0], idl


def test_3_cold_decline_never_replays_the_body(monkeypatch):
    """A soft decline of the ARMED arm (rows with graphs -> rows switch here) ends the cold round WITHOUT the body graph -- the whole point of the
    split: no window, no GEMM chain. MUTANT "Body-Replay trotz Decline": the second arm wait would be launched / body_graphs[8].n > 0 -> red.
    MUTANT "hot/cold-Weiche ignoriert t_last_served" here shows as: with the decline every round stays cold (t_last_served never updates) and the
    declines count exactly."""
    monkeypatch.delenv("FLLIPER_V100_COLD_SPLIT", raising=False)
    monkeypatch.setenv("FLLIPER_V100_COLD_AFTER_S", "0")             # idle compare > 0 always -> every round cold
    lines = []
    monkeypatch.setattr(P, "log", lambda s: lines.append(s))
    clk = _Clock()
    p = _peer(monkeypatch, [(SOFT_ROWS, 8, 1)] * 3, graphs=(8,), clk=clk)   # rows switch to 8 (has a graph) -> round not consumed
    assert P.V100Peer._serve_loop(p) == "script end"
    # one arm replay per scripted decline PLUS one for the round whose wait first notices the end of the script (the stop is read after the replay)
    assert p.arm_graphs[8].n == 4, p.arm_graphs[8].n
    assert p.body_graphs[8].n == 0, p.body_graphs[8].n               # NO body replay without the started word
    assert p.graphs[8].n == 0                                        # cold never takes the hot graph either
    s = p.stats
    assert s.get("cold_declines", 0) == 4 and s.get("cold_rounds", 0) == 0, s
    assert s["rounds"] == 0 and s["graph_rounds"] == 0, s            # a declined window is not a served round
    idl = [x for x in lines if x.startswith("V100-IDLELOAD")]
    assert len(idl) == 1 and "cold_rounds=0 declines=1 split=on" in idl[0], idl   # written at the FIRST event only


def test_4_hot_after_a_recent_round_even_with_graphs_present(monkeypatch):
    """With the split on and graphs present, a round shortly after the last served one takes ONLY graphs[rows] -- the hot path stays byte-for-byte.
    MUTANT "hot/cold-Weiche ignoriert t_last_served": every round would take arm/body -> graphs[8].n == 0 and arm.n == 2 -> red."""
    monkeypatch.delenv("FLLIPER_V100_COLD_SPLIT", raising=False)
    monkeypatch.setenv("FLLIPER_V100_COLD_AFTER_S", "1000")
    lines = []
    monkeypatch.setattr(P, "log", lambda s: lines.append(s))
    clk = _Clock(start=1.0)
    p = _peer(monkeypatch, [None, None], graphs=(8,), clk=clk)
    p._t_last_served = 1.0                                           # a round served just now
    assert P.V100Peer._serve_loop(p) == "script end"
    # two served rounds + the round whose wait hits the end of the script: the hot replay runs BEFORE the stop is noticed
    assert p.graphs[8].n == 3 and p.arm_graphs[8].n == 0 and p.body_graphs[8].n == 0
    assert p.stats["rounds"] == 2 and p.stats.get("cold_rounds", 0) == 0
    assert not [x for x in lines if x.startswith("V100-IDLELOAD")]


def test_5_switch_off_never_takes_arm_or_body(monkeypatch):
    """FLLIPER_V100_COLD_SPLIT=0 with graphs present and idle long: still the hot single graph, every round, and no IDLELOAD line at all.
    MUTANT: the switch ignored (always split) -> arm_graphs[8].n == 2 -> red."""
    monkeypatch.setenv("FLLIPER_V100_COLD_SPLIT", "0")
    monkeypatch.setenv("FLLIPER_V100_COLD_AFTER_S", "0")
    lines = []
    monkeypatch.setattr(P, "log", lambda s: lines.append(s))
    clk = _Clock()
    p = _peer(monkeypatch, [None, None], graphs=(8,), clk=clk)
    assert P.V100Peer._serve_loop(p) == "script end"
    # two served rounds + the round whose wait hits the end of the script: the hot replay runs BEFORE the stop is noticed
    assert p.graphs[8].n == 3 and p.arm_graphs[8].n == 0 and p.body_graphs[8].n == 0
    assert p.stats["rounds"] == 2
    assert not [x for x in lines if x.startswith("V100-IDLELOAD")]


def test_6_the_idleload_line_rides_the_first_and_every_256th_cold_event(monkeypatch):
    """Cold_rounds counts every cold round; the line is written at the FIRST and every IDLELOAD_LOG_EVERY-th (256th) event by the event COUNT, never
    by a timer. MUTANT "counts only declines": the line would miss the rounds -> the first line's cold_rounds=1 / round total go red."""
    assert P.IDLELOAD_LOG_EVERY == 256
    monkeypatch.delenv("FLLIPER_V100_COLD_SPLIT", raising=False)
    monkeypatch.setenv("FLLIPER_V100_COLD_AFTER_S", "0")             # idle > 0 every edge -> cold every round
    lines = []
    monkeypatch.setattr(P, "log", lambda s: lines.append(s))
    clk = _Clock()
    p = _peer(monkeypatch, [None] * 600, graphs=(8,), clk=clk)       # 300 cold rounds x (arm + body) waits
    assert P.V100Peer._serve_loop(p) == "script end"
    assert p.stats["rounds"] == 300 and p.stats.get("cold_rounds", 0) == 300, p.stats
    idl = [x for x in lines if x.startswith("V100-IDLELOAD")]
    assert len(idl) == 2, [x[:80] for x in idl]
    assert "cold_rounds=1 declines=0 split=on" in idl[0] and "cold_rounds=256 declines=0 split=on" in idl[1], idl


# ------------------------------------------------------------------------------------------------------------------------------ capture
class _DS:
    def __init__(self):
        self.v = np.zeros(16, dtype=np.int64)

    def data_ptr(self):
        return 0

    def fill_(self, x):
        self.v.fill(int(x))

    def __setitem__(self, i, x):
        self.v[int(i)] = int(x)


def _cap_peer(monkeypatch, lines, memop="off", raise_at=0):
    """A peer with just what ``_capture`` touches on a CPU world: graph instances counted, mem_get_info loses 100 bytes per call and RECORDS the
    graph count at every measurement (the split must be INSIDE the measurement window). ``raise_at``: the Nth graph creation raises."""
    state = {"made": 0, "calls": 0, "snaps": []}

    def cg():
        state["made"] += 1
        if raise_at and state["made"] == raise_at:
            raise RuntimeError(f"boom at graph {raise_at}")
        return _Graph(hs=p_holder["hs"])

    def mem_get_info(dev=None):
        state["calls"] += 1
        state["snaps"].append(state["made"])
        return (1_000_000 - 100 * state["calls"], 2_000_000)

    mm = types.SimpleNamespace(PEERWAIT_TAG="PW", memop_gate_off=lambda k: contextlib.nullcontext(), v100_ctx_map_path=lambda: "alloc",
                               peerwait_memop_setup=lambda *a, **k: (memop == "on", "stub"), cas_io=lambda *a, **k: object(),
                               PeerWaitRelease=lambda *a, **k: object(), peerwait_expect=lambda *a, **k: 0, peerwait_memop_state=lambda k: (True, 1, 0))
    monkeypatch.setattr(torch.cuda, "stream", lambda s=None: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", lambda g=None, *, pool=None, stream=None: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", cg)
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(P, "capture_guard", lambda: contextlib.nullcontext())
    monkeypatch.setattr(P, "load_peermemop_lib", lambda: mm)
    monkeypatch.setattr(P, "log", lambda s: lines.append(s))
    p = object.__new__(P.V100Peer)
    p.K = types.SimpleNamespace(K={"FORMHP_ABORT_HOST_RELEASE": 9}, lib=None, arm_wait=lambda *a, **k: None, wait=lambda *a, **k: None,
                                put=lambda *a, **k: None)
    p.lib = types.SimpleNamespace(work_for=lambda R: "wk", decode_into=lambda wk, layer, h, ids, w: "out", plan=None)
    p.g = types.SimpleNamespace(layers_per_round=2)
    p.h_buf, p.ids_buf, p.w_buf = np.zeros((32, 4)), np.zeros((32, 4), dtype=np.int32), np.zeros((32, 4), dtype=np.float32)
    # ``_memop_setup`` names these ep fields in its MEMOP line (and in the release geometry when memop is on)
    p.ep = types.SimpleNamespace(counter_base=0, layers_per_round=2, max_uses_per_window=8, req_flag_off=0)
    p.win = types.SimpleNamespace(dptr=0)
    p.words = types.SimpleNamespace(data_ptr=lambda: 0)
    p.arm = types.SimpleNamespace(copy_=lambda *a, **k: None)      # _round_body / _arm_body pass it to the armed wait
    p.h_state = types.SimpleNamespace(copy_=lambda *a, **k: None)
    p.d_state = _DS()
    p.hs_np = np.zeros(8, dtype=np.uint64)
    # ``_memop_setup`` stores the release object on it; an ndarray takes no attributes, so the stub is a plain namespace
    p.words_np = types.SimpleNamespace()
    p.stream = types.SimpleNamespace(synchronize=lambda: None)
    p.dev = types.SimpleNamespace(index=0)
    p.rank, p.seat = 3, 1
    p.graphs, p.arm_graphs, p.body_graphs = {}, {}, {}
    p.graph_pool, p.memop_release = None, None
    p.memop_on, p.memop_why = False, "not decided"
    p.idle_split_on, p.idle_split_why, p._t_last_served = True, "", 0.0
    p_holder["hs"] = p.hs_np
    p_holder["state"] = state
    return p


p_holder: dict = {}


def test_7_capture_builds_arm_and_body_per_bucket_inside_the_measurement():
    """With memop OFF and the switch on: THREE graphs per bucket (hot, arm, body), all inside the same measurement window -- the snapshot of the
    graph count at every mem_get_info read is [0, 3, 6] for buckets (8, 16): nothing of the split's VRAM cost hides outside the V100-GRAPH-POOL
    measurement, graph_bytes covers all six creations. MUTANT "split outside the pool/measurement": the snap list / graph_bytes go red.
    MUTANT "memop_on => keep building split": covered by test_8."""
    lines = []

    class _MP:   # minimal monkeypatch stand-in (also usable outside pytest via the dry-run harness)
        @staticmethod
        def setattr(obj, name, value):
            setattr(obj, name, value)
    p = _cap_peer(_MP(), lines)
    P.V100Peer._capture(p, (8, 16))
    assert sorted(p.graphs) == sorted(p.arm_graphs) == sorted(p.body_graphs) == [8, 16]
    assert sum(g.n for g in p.graphs.values()) == 2          # the hot graphs replay once per bucket (dry replay); the split adds two REPLAYS per bucket on top
    assert sum(g.n for g in p.arm_graphs.values()) == 2 and sum(g.n for g in p.body_graphs.values()) == 2
    assert p_holder["state"]["snaps"] == [0, 3, 6], p_holder["state"]["snaps"]
    assert p.graph_bytes == 200 and sorted(p.graph_bucket_bytes) == [8, 16]
    assert p.idle_split_on is True
    assert not [x for x in lines if x.startswith("V100-IDLELOAD split off")]   # split ON: no named off-line


def test_8_capture_failure_names_off_and_keeps_the_hot_path():
    """The THIRD graph creation (the arm graph of bucket 8) raises: a BENANNTE off-line, both split dicts emptied, the hot graphs of BOTH buckets
    still captured, boot alive (the call returns). MUTANT "Capture-Fehler toedlich statt benannt": the raise would escape and the test dies.
    MUTANT "half entries kept": the dicts would not be empty -> red."""
    lines = []

    class _MP:
        @staticmethod
        def setattr(obj, name, value):
            setattr(obj, name, value)
    p = _cap_peer(_MP(), lines, raise_at=2)
    P.V100Peer._capture(p, (8, 16))                          # must NOT raise
    assert sorted(p.graphs) == [8, 16]
    assert p.arm_graphs == {} and p.body_graphs == {}
    assert p.idle_split_on is False and p.idle_split_why.startswith("capture failed at rows 8")
    off = [x for x in lines if x.startswith("V100-IDLELOAD split off")]
    assert len(off) == 1 and "boom at graph 2" in off[0], off


def test_9_memop_on_keeps_the_single_graph_with_the_named_line():
    """memop ON (Memop-Knoten im Graph): the split is NOT built -- one named line "V100-IDLELOAD split off (memop on)" and the single hot graph per
    bucket as today. MUTANT "split despite memop on": the arm/body dicts would be filled -> red."""
    lines = []

    class _MP:
        @staticmethod
        def setattr(obj, name, value):
            setattr(obj, name, value)
    p = _cap_peer(_MP(), lines, memop="on")
    P.V100Peer._capture(p, (8, 16))
    assert p.memop_on is True
    assert sorted(p.graphs) == [8, 16] and p.arm_graphs == {} and p.body_graphs == {}
    off = [x for x in lines if x.startswith("V100-IDLELOAD split off")]
    assert len(off) == 1 and off[0].startswith("V100-IDLELOAD split off (memop on)"), off


def test_11_a_cold_arm_without_abort_and_without_started_is_a_named_defect_not_a_served_round(monkeypatch):
    """Review 11.12. hint 4: ab == 0 with the started word missing must not count as a served round (round_no += 1 over a window nobody consumed). The cold round raises
    V100PeerError naming it; no body graph is replayed. MUTANT: drop the check in ``_serve_cold_round`` -> the aftermath counts a round and this test goes red."""
    p = _peer(monkeypatch, ["defect"])
    with pytest.raises(P.V100PeerError, match="no abort word and without the started word"):
        P.V100Peer._serve_loop(p)
    assert p.body_graphs[8].n == 0 and p.stats["rounds"] == 0, (p.body_graphs[8].n, p.stats)
