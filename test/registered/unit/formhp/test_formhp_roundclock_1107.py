# SPDX-License-Identifier: Apache-2.0
"""formhp-roundclock-1107: the per-seat round instruments of an N-partner Form B world and the static-seat rule of the swap planners.

(C) boot 230v5k (5 cards, both V100 seats swaps=0): the ring job of the cascade iterated EVERY partner tier and sent a PREPARE of 96 cells
    to both V100 seats, which refused it by NACK ("started without a swap lane"). A partner tier whose class is STATIC is
    never planned; the three-card table plans as before. CPU only."""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe.expert_heat_migration import DEFAULT_TIER_CLASS, tier_class_table  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

L, E = 3, 20
SEAT_TIERS = {1: 0, 2: 1, 4: 2, 5: 3}  # four partners: two 3080-class seats, two external seats (tier codes 4 / 5)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv(sc.STATIC_SEATS_ENV, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_RING_ADAPT", "0")
    return monkeypatch


def _driver(tier_class):
    """3 layers x 20 experts, homes on host / 1 / 2 / 4 / 5 by e % 5 (code 3 -> host), no spare anywhere: every card is short of 2."""
    codes = (TIER_HOST, 1, 2, 4, 5)
    tier_of = np.array([[codes[e % 5] for e in range(E)] for _ in range(L)], np.int32)
    slot_of = np.array([[e // 5 for e in range(E)] for _ in range(L)], np.int32)
    heat = np.array([[float(e) for e in range(E)] for _ in range(L)])
    rows = {"n": 0}

    def cpu_row_for(l, e, taken):
        rows["n"] += 1
        return 100 + rows["n"], False

    return types.SimpleNamespace(
        settings=types.SimpleNamespace(ring_slots=2),
        executor=types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=tier_of, slot_of=slot_of), heat=heat,
                                       cfg=types.SimpleNamespace(pinned={}, tier_class=tuple(tier_class))),
        seat_of_tier=dict(SEAT_TIERS),
        _spare_counts=lambda tier: np.zeros(L, np.int64),
        _cpu_row_for=cpu_row_for,
    )


def _sources(moves):
    assert all(m[4] == TIER_CPU for m in moves)
    return {int(m[2]) for m in moves}


def test_static_seats_are_never_a_ring_card(env):
    tc = tier_class_table(4, static_seats=(2, 3))  # the two external seats started with swaps=0
    drv = _driver(tc)
    assert sc.static_partner_tiers(drv) == frozenset({4, 5})
    moves = sc.CascadeSwapDriver._ring_moves(drv, lambda seat: True)
    assert _sources(moves) == {TIER_HOST, 1, 2}          # 230v5k: tiers 4 / 5 got a 96-cell PREPARE here
    assert len(moves) == 3 * L * 2                        # 2 spares x 3 layers x the three lane-holding cards


def test_swapping_external_seats_stay_ring_cards(env):
    drv = _driver(tier_class_table(4, static_seats=()))
    assert sc.static_partner_tiers(drv) == frozenset()
    assert _sources(sc.CascadeSwapDriver._ring_moves(drv, lambda seat: True)) == {TIER_HOST, 1, 2, 4, 5}


def test_three_card_table_plans_as_before(env):
    assert sc.static_partner_tiers(types.SimpleNamespace(cfg=types.SimpleNamespace(tier_class=DEFAULT_TIER_CLASS))) == frozenset()
    assert sc.static_partner_tiers(types.SimpleNamespace()) == frozenset()       # no table at all (a test double): nothing static


def test_switch_off_is_the_old_ring(env):
    env.setenv(sc.STATIC_SEATS_ENV, "0")
    drv = _driver(tier_class_table(4, static_seats=(2, 3)))
    assert sc.static_partner_tiers(drv) == frozenset()
    assert _sources(sc.CascadeSwapDriver._ring_moves(drv, lambda seat: True)) == {TIER_HOST, 1, 2, 4, 5}


def test_on_line_and_feature_effect(env, caplog):
    from flliper.srt import feature_effect as fe

    drv = _driver(tier_class_table(4, static_seats=(2, 3)))
    with caplog.at_level("INFO"):
        sc.CascadeSwapDriver._ring_moves(drv, lambda seat: True)
        sc.CascadeSwapDriver._ring_moves(drv, lambda seat: True)
    on = [r.getMessage() for r in caplog.records if sc.STATIC_SEATS_MARK in r.getMessage()]
    assert len(on) == 1 and "[4, 5]" in on[0] and "swap-static-seats" in on[0]      # once per process (driver)
    f = fe._FEATURES.get("swap-static-seats")
    assert f is not None and f.hyp.metric == "static_nacks" and f.hyp.target == 0.0


def test_nack_of_a_static_seat_is_read_and_drops_the_job(env, monkeypatch):
    """Before: _nack_drop read NACKs only with mail-only seats -- a static seat's NACK went unread (230v5k: mail-only seats=0)."""
    got = [{"seat": 2, "peer": 3, "layer": 7, "expert": 11, "capacity": 0, "held": 0}]
    ctl = types.SimpleNamespace(verify=lambda block=False: None, take_nacks=lambda job: list(got))
    drv = _driver(tier_class_table(4, static_seats=(2, 3)))
    drv.control, drv.skips, drv.external_seats = ctl, {}, frozenset()
    drv._stage_claim_clear = lambda why: None
    drv.job, drv.state, drv.IDLE, drv._cancel, drv._in_commit = object(), "x", "idle", True, True
    monkeypatch.setattr(sc, "set_room_share", lambda n: None)
    assert sc.CascadeSwapDriver._nack_drop(drv, types.SimpleNamespace(id=5), "PREPARE") is True
    assert drv.skips["v100_nack"] == 1 and (7, 4) in drv.executor.v100_hold and drv.job is None
    env.setenv(sc.STATIC_SEATS_ENV, "0")  # off + no mail-only seat: not read, as before
    drv.job = object()
    assert sc.CascadeSwapDriver._nack_drop(drv, types.SimpleNamespace(id=6), "PREPARE") is False


# ======================================================================================================================================
# (A) the per-seat seen table of the N-partner exchange (kernel over the host simulation + host readout + FORMHP-PEERSKEW N-seat line)
# ======================================================================================================================================
import ctypes  # noqa: E402
import re  # noqa: E402

import torch  # noqa: E402

from flliper.srt import formhp_graphclock as gc  # noqa: E402
from flliper.srt import formhp_peerskew as ps  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as ops  # noqa: E402

vp, i32 = ctypes.c_void_p, ctypes.c_int32


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    import formhp_npeer_golden_1106 as golden

    lib = golden.build_sim(str(tmp_path_factory.mktemp("rc1107")))
    N, Dp = ops.XchgEndpointNC, ops.DoorEndpointC
    lib.formhp_simn_wait_add_skip.argtypes = [N, vp, i32, i32, i32, vp, i32]
    lib.formhp_simn_tail.argtypes = [N, Dp, vp, vp, vp, i32, i32, i32, i32, vp, vp, vp, vp, i32, i32, i32]
    lib.formhp_xchgn_abi.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    lib.golden = golden
    return lib


def test_seat_table_stride_and_abi_are_pinned(sim):
    with open(os.path.join(ops.CSRC_DIR, "formhp_xchg_kernels.cu"), encoding="utf-8") as fh:
        src = fh.read()
    assert "#define FORMHP_XCHG_SEAT_TRACE_STRIDE FORMHP_XCHG_MAX_PEERS" in src
    assert gc.SEAT_TRACE_STRIDE == ops.XCHG_MAX_PEERS == 6
    buf = (ctypes.c_uint64 * 8)()
    assert sim.formhp_xchgn_abi(buf, 8) == 8
    assert tuple(int(v) for v in buf) == ops.xchgn_abi_want(1)        # sizeof grew by the pointer, mirror and library agree
    assert ops.XchgEndpointNC.seat_trace.offset == ops.XchgEndpointNC.hdr_flags.offset + 4
    assert not hasattr(ops.XchgEndpointC(), "seat_trace")              # the legacy endpoint (three-card form): untouched
    # the legacy overload returns null -> the store is compiled out of the two-partner kernels
    assert re.search(r"formhp_xchg_seat_trace\(const FormhpXchgEndpoint&\)\s*\{\s*return nullptr;", src)


def _scratch(sim, want, layer, part_bytes=4):
    x, d = sim.golden.sim_endpoints(part_bytes, n_peers=len(want))
    gen = torch.Generator().manual_seed(1107)
    sc_ = ops._TailScratch(x, d, "cpu", rows=8, layer=layer, want=want, cpu=False, gen=gen)
    L = int(x.layers_per_round)
    tr = torch.zeros((L, gc.TRACE_STRIDE), dtype=torch.int64)
    st = torch.zeros((L, gc.SEAT_TRACE_STRIDE), dtype=torch.int64)
    sc_.xep.trace, sc_.xep.seat_trace = tr.data_ptr(), st.data_ptr()
    return sc_, tr, st


@pytest.mark.parametrize("kernel", ["wait_add_skip", "tail"])
def test_every_seat_gets_its_own_stamp_and_the_two_old_words_stay(sim, kernel):
    want = (1, 1, 0, 1)  # seat 2 has no entries in this layer: not waited on -> 0
    sc_, tr, st = _scratch(sim, want, layer=1)
    t = sc_.t
    if kernel == "wait_add_skip":
        assert sim.formhp_simn_wait_add_skip(sc_.xep, t["total"].data_ptr(), 8, 1, 3, t["seat_ctl"].data_ptr(), 64) == 0
    else:
        assert sim.formhp_simn_tail(sc_.xep, sc_.dep, t["total"].data_ptr(), t["out"].data_ptr(), t["slots"].data_ptr(), sim.golden.SIM_TOPK,
                                    8, 1, 2, t["seat_ctl"].data_ptr(), t["n_cold"].data_ptr(), t["door_ctl"].data_ptr(),
                                    t["grid_ctl"].data_ptr(), 3, 64, 1) == 0
    row, x = st[1].tolist(), tr[1].tolist()
    assert all(row[s] > 0 for s in (0, 1, 3)) and row[2] == 0 and row[4] == row[5] == 0
    assert x[gc.SEAT_SEEN[0]] == row[0]                                  # seat 0's word = the table's seat 0
    assert x[gc.SEAT_SEEN[1]] == max(row[1:4])                           # the old second word = the latest of seats 1..3
    assert x[gc.SEATS_STAMPED] == 1
    assert st[0].tolist() == [0] * 6 and st[2].tolist() == [0] * 6       # only the waited layer's row is written


def test_a_null_seat_table_writes_nothing_and_the_sums_are_unchanged(sim):
    want = (1, 1, 1, 1)
    a, _, st_a = _scratch(sim, want, layer=0)
    b, _, _ = _scratch(sim, want, layer=0)
    b.xep.seat_trace = None
    for s_ in (a, b):
        t = s_.t
        assert sim.formhp_simn_wait_add_skip(s_.xep, t["total"].data_ptr(), 8, 0, 3, t["seat_ctl"].data_ptr(), 64) == 0
    assert torch.equal(a.t["total"].view(torch.int32), b.t["total"].view(torch.int32))
    assert all(v > 0 for v in st_a[0].tolist()[:4])


def test_self_test_scratch_never_carries_the_clock_table(sim):
    x, d = sim.golden.sim_endpoints(4, n_peers=4)
    x.seat_trace = 0xDEAD000
    s_ = ops._TailScratch(x, d, "cpu", rows=4, layer=0, want=(1, 1, 1, 1), cpu=False, gen=torch.Generator().manual_seed(1))
    assert not s_.xep.seat_trace


# ------------------------------------------------------------------ host readout
def _rows(L, rs=1000):
    X = [[0] * gc.TRACE_STRIDE for _ in range(L)]
    for l in range(L):
        X[l][gc.REQ_STORED], X[l][gc.WAIT_OK], X[l][gc.SEATS_STAMPED] = rs, rs + 10_000, 1
    return X


def test_seat_legs_are_layer_aligned_per_seat():
    X = _rows(3)
    S = [[0] * gc.SEAT_TRACE_STRIDE for _ in range(3)]
    S[0][:4] = [3000, 5000, 9000, 4000]
    S[1][:4] = [2000, 0, 0, 0]
    X[2][gc.SEATS_STAMPED] = 0          # not stamped: left out
    S[2][:4] = [1, 1, 1, 1]
    out = gc.seat_legs_from_trace(X, S, 3, 4)
    assert out["seat_n_layers"] == [0, 1]
    assert out["seat_n"][0] == [2.0, 4.0, 8.0, 3.0]
    assert out["seat_n"][1] == [1.0, None, None, None]
    S[0][1] = 99_999                    # outside [REQ_STORED, WAIT_OK]: no value
    assert gc.seat_legs_from_trace(X, S, 3, 4)["seat_n"][0][1] is None


def test_clock_allocates_the_table_only_for_more_than_two_seats(monkeypatch, caplog):
    monkeypatch.delenv("FLLIPER_FORMHP_SEAT_TRACE", raising=False)
    assert gc.FormhpGraphClock(4, "cpu", seats=2).seat_ptr == 0       # three-card form: no table, no copy, no ring slot
    with caplog.at_level("INFO"):
        c = gc.FormhpGraphClock(4, "cpu", seats=4)
    assert c.seat_ptr != 0 and tuple(c.seat_trace.shape) == (4, gc.SEAT_TRACE_STRIDE)
    assert any(gc.SEAT_TRACE_MARK + " ON" in r.getMessage() for r in caplog.records)
    monkeypatch.setenv("FLLIPER_FORMHP_SEAT_TRACE", "0")
    assert gc.FormhpGraphClock(4, "cpu", seats=4).seat_ptr == 0


def test_graph_wiring_hands_the_table_only_to_an_n_partner_backend():
    import inspect

    from flliper.srt import formhp_graph_wiring as gw

    src = inspect.getsource(gw.attach_graph_runtime)
    assert "seats=len(getattr(rt.exchange.geometry, \"peers\", None) or ()) or 2" in src
    assert '{"seat_trace": clock.seat_ptr} if getattr(clock, "seat_ptr", 0) else {}' in src
    src = inspect.getsource(ops.xchg_endpoint)
    assert "if isinstance(ep, XchgEndpointNC):" in src and "ep.seat_trace = seat_trace or None" in src


# ------------------------------------------------------------------ FORMHP-PEERSKEW N-seat line
def _rec(seat_vals, L):
    """One sampled replay: every layer stamped, seat k's leg = seat_vals[k] (+ layer)."""
    lay = list(range(L))
    sv = [[None if v is None else float(v + l) for v in seat_vals] for l in lay]
    rest = [max(v for v in row[1:] if v is not None) for row in sv]
    return {"legs": {"seat_layers": lay, "seat0": [row[0] for row in sv], "seat1": rest, "seat_n_layers": lay, "seat_n": sv}}


def test_peerskew_n_seat_line_names_every_seat_and_the_bottleneck():
    out = []
    sk = ps.LayerSkew(3, every_lines=1, emit=out.append)
    sk.feed([_rec([100, 150, 400, 120], 3) for _ in range(5)], None)
    sk.note_line()
    line = out[-1]
    f = dict(kv.split("=", 1) for kv in line.split(" (")[0].split()[1:])
    assert f["seats"] == "4"
    assert f["seat2_med_us"] == "400.0,401.0,402.0"                       # seat 2 ALONE (was hidden in "seat1" = latest of 1..3)
    assert f["seatrest_med_us"] == "400.0,401.0,402.0" and f["seat1_med_us"] == "150.0,151.0,152.0"
    assert f["seat_sum_med_ms"] == "0.303,0.453,1.203,0.363"
    assert f["last_share"] == "0.000,0.000,1.000,0.000" and f["last_n"] == "15"
    # gapdyn over N seats: max - mean = 400 - 192.5 = 207.5 per layer, 3 layers
    assert f["gapdyn_mean_ms"] == "0.623" and f["absgap_med_us"] == "300.0,300.0,300.0"
    sk.feed([_rec([100, 150, 400, 120], 3)], None)  # windows are disjoint: the next line counts only its own samples
    sk.note_line()
    assert " last_n=3 " in out[-1]


def test_peerskew_two_seat_line_is_unchanged_without_the_table():
    out = []
    sk = ps.LayerSkew(2, every_lines=1, emit=out.append)
    sk.feed([{"legs": {"seat_layers": [0, 1], "seat0": [10.0, 20.0], "seat1": [30.0, 10.0]}}], None)
    sk.note_line()
    assert out[-1].startswith("FORMHP-PEERSKEW rank=0 layers=2 lines=1 samples_med=1 seat0_med_us=10.0,20.0 seat1_med_us=30.0,10.0 ")
    assert "seats=" not in out[-1] and "last_share" not in out[-1]


# ======================================================================================================================================
# (B) FORMHP-PEER-ROUNDCLOCK (formhp_peer_roundclock.py): one line format for every partner process
# ======================================================================================================================================
import importlib.util  # noqa: E402
import inspect  # noqa: E402

from flliper.srt.layers.moe import formhp_peer_roundclock as rcm  # noqa: E402


def _peer_trace(L, base=10_000_000, compute_us=200, put_us=10, host_us=300):
    """A complete ordered round of the peer kernels' stamps (ns): per layer wait -> copy -> compute -> put, the host's turn between."""
    T = [[0] * rcm.TRACE_STRIDE for _ in range(L)]
    t = base
    for l in range(L):
        we = t
        wo = we + (5000 if l == 0 else host_us * 1000)
        ce = wo + 1000
        se = ce + compute_us * 1000
        rs = se + put_us * 1000
        T[l][rcm.WAIT_ENTER], T[l][rcm.WAIT_OK], T[l][rcm.COPY_END], T[l][rcm.STORE_ENTER], T[l][rcm.REQ_STORED] = we, wo, ce, se, rs
        t = rs
    return T


def test_trace_slots_are_the_protocol_headers():
    with open(os.path.join(os.path.dirname(rcm.__file__), "formhp_door_protocol.h"), encoding="utf-8") as fh:
        h = fh.read()
    for name, v in (("STORE_ENTER", rcm.STORE_ENTER), ("REQ_STORED", rcm.REQ_STORED), ("WAIT_ENTER", rcm.WAIT_ENTER),
                    ("WAIT_OK", rcm.WAIT_OK), ("COPY_END", rcm.COPY_END), ("STRIDE", rcm.TRACE_STRIDE)):
        assert re.search(rf"#define FORMHP_TRACE_{name} {v}\b", h), name


def test_trace_terms_equal_the_peergraph_segments():
    from flliper.srt import formhp_peer_graph as pg

    T = _peer_trace(4)
    a = rcm.trace_terms(T, 4)
    b = pg.roundclock_terms(pg.peer_segments(T, 4))
    assert a == pytest.approx(b)
    assert a["compute"] == pytest.approx(0.8) and a["put"] == pytest.approx(0.04)
    assert a["wait"] == pytest.approx(0.9) and a["idle"] == pytest.approx(0.005)
    T[2][rcm.COPY_END] = 0
    assert rcm.trace_terms(T, 4) is None                                    # an aborted layer: not a round


def test_roundclock_line_every_n_rounds_with_the_feature_effect_line():
    out = []
    rc = rcm.RoundClock(rank=3, seat=2, kind="v100", every=4, layers=4, emit=out.append)
    for i in range(4):
        if rc.sample_due(i * 8):
            rc.note_trace(_peer_trace(4, compute_us=200 + 100 * i))
        assert (rc.note_round(6, 20.0 + i) is None) == (i < 3)
    line, fe = out
    assert line.startswith("FORMHP-PEER-ROUNDCLOCK rank=3 seat=2 kind=v100 kernel=- rounds=4 rows_p50=6 rows_max=6 replay_ms=22.00/23.00 ")
    assert " compute_ms=1.60/1.60 " in line and " trace_n=2 " in line          # sampled rounds 0 and 16: 0.8 / 1.6 ms, upper median
    assert fe.startswith("FEATURE-EFFECT name=peer-roundclock rank=3 seat=2 kind=v100 kernel=- active=1 metric=card_ms p50=1.640 ")
    assert " verdict=MEASURED " in fe
    rc.note_round(6, 1.0)                                                    # the next window starts empty
    assert rc.trace_n == 0 and rc.rounds == 5


def test_switch_zero_is_off(monkeypatch):
    monkeypatch.setenv(rcm.ENV, "0")
    assert rcm.from_env(rank=1, seat=0, kind="x", layers=4) is None
    monkeypatch.delenv(rcm.ENV)
    assert rcm.from_env(rank=1, seat=0, kind="x", layers=4).every == rcm.DEFAULT_EVERY == 256


def test_module_is_standalone_for_the_v100_peer():
    """The V100 peer loads it by file path in an env without flliper: stdlib imports only."""
    with open(rcm.__file__, encoding="utf-8") as fh:
        src = fh.read()
    imports = re.findall(r"^(?:from|import)\s+([\w.]+)", src, re.M)
    assert set(imports) <= {"__future__", "os", "time", "typing"}, imports
    spec = importlib.util.spec_from_file_location("rc_standalone", rcm.__file__)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.MARK == "FORMHP-PEER-ROUNDCLOCK"


def test_v100_peer_wires_the_trace_before_the_capture_and_notes_every_round():
    from flliper.srt.layers.moe import formhp_v100_peer as vp_

    init = inspect.getsource(vp_.V100Peer.__init__)
    assert init.index("self.ep.trace = self.trace.data_ptr()") < init.index("self._capture(")
    serve = inspect.getsource(vp_.V100Peer._serve_loop)   # review L5 (t2events): serve_forever is a try/finally wrapper, the loop is _serve_loop
    assert "rc.note_round(rows, (t_done - t_launch) * 1e3)" in serve and "rc.note_trace(self.h_trace)" in serve
    assert serve.index("self.h_trace.copy_(self.trace, non_blocking=True)") < serve.index("ev.record(self.stream)")
    assert vp_.load_roundclock_lib().MARK == rcm.MARK


def test_marlin_peer_clock_notes_every_round_and_its_sampled_trace(monkeypatch):
    from flliper.srt import formhp_peer_graph as pg

    monkeypatch.setenv(rcm.ENV, "2")
    out = []
    c = pg.PeerGraphClock(4, "cpu", rank=1, seat=0, every=2, per_line=99)
    c.rclk_emit = out.append
    for rno in (0, 1):
        c.before(rno)
        if rno == 0:
            c.trace.copy_(torch.tensor(_peer_trace(4), dtype=torch.int64))
        c.after(rows=6, wall_s=0.02, arm_s=0.0, replays=rno + 1, eager_rounds=0)
    line = out[0]
    assert line.startswith("FORMHP-PEER-ROUNDCLOCK rank=1 seat=0 kind=cpu kernel=marlin rounds=2 rows_p50=6 ")
    assert " compute_ms=0.80/0.80 " in line and " trace_n=1 " in line


# ======================================================================================================================================
# (D) FORMHP-COLD-SOURCE: the decode's cold lookups by the source of their CPU row
# ======================================================================================================================================
from flliper.srt import formhp_cold_source as cs  # noqa: E402


def _cold_world():
    """2 layers x 10 experts. Layer 0 CPU rows: 0 ordinary, 1-3 RESERVE, 4 an S5e copy. Experts: e0 host, e1 -> row 0 (cpu), e2 -> row 1
    (reserve, LENT now), e3 -> row 2 (reserve, a grow demotion), e4 -> row 4 (copy row: a map defect in decode), e5 -> row 9 (outside)."""
    R = types.SimpleNamespace
    rows = {0: [R(_reserve=False), R(_reserve=True), R(_reserve=True), R(_reserve=True), R(_reserve=False)], 1: [R(_reserve=True)]}
    tier_of = np.zeros((2, 10), np.int32)
    cpu_row = np.full((2, 10), -1, np.int32)
    for e, r in ((1, 0), (2, 1), (3, 2), (4, 4), (5, 9)):
        tier_of[0, e], cpu_row[0, e] = TIER_CPU, r
    tier_of[1, 7], cpu_row[1, 7] = TIER_CPU, 0
    heat = np.zeros((2, 10), np.int32)
    heat[0, :6] = [9, 2, 3, 4, 5, 6]
    heat[1, 7] = 1
    heat[0, 8] = 0  # not routed: never cold
    src = cs.ColdSource(rows_of=lambda l: rows.get(l), copy_rows=lambda: {0: {4}}, lent=lambda: {0: {2: 1}}, every=2, per_line=2)
    return src, heat, tier_of, cpu_row


def test_cold_lookups_split_by_row_source():
    src, heat, tier_of, cpu_row = _cold_world()
    got = src.classify(heat, tier_of, cpu_row)
    assert got == {"lent": {"uniq": 1, "lk": 3}, "reserve": {"uniq": 2, "lk": 4 + 1}, "cpu": {"uniq": 1, "lk": 2},
                   "copy": {"uniq": 1, "lk": 5}, "unknown": {"uniq": 1, "lk": 6}}
    assert sum(v["uniq"] for v in got.values()) == int(((heat > 0) & (tier_of == TIER_CPU)).sum())  # = FORMHP-ROUND's unit


def test_cold_source_samples_every_kth_round_and_emits_line_and_effect():
    from flliper.srt import feature_effect as fe

    src, heat, tier_of, cpu_row = _cold_world()
    out = []
    src.emit = out.append
    for _ in range(3):
        assert src.on_rows(heat, tier_of, cpu_row) is None                 # rounds 1, 2 (sample 1), 3
    line = src.on_rows(heat, tier_of, cpu_row)                              # round 4 = sample 2 -> the line
    assert line == out[0] and line.startswith("FORMHP-COLD-SOURCE rank=0 samples=2 every=2 cold_uniq=6.0/6.0 lent_uniq=1.0/1.0 ")
    assert " reserve_uniq=2.0/2.0 cpu_uniq=1.0/1.0 copy_uniq=1.0/1.0 unknown_uniq=1.0/1.0 " in line and " lent_share=0.167 " in line
    f = fe._FEATURES.get("cold-source")
    assert f is not None and f.hyp.metric == "lent_uniq" and f.hyp.target == 0.0
    assert src.on_line().startswith("FORMHP-COLD-SOURCE ON: every 2th drained decode round")


def test_cold_source_is_wired_on_the_observer_drain_and_switchable(monkeypatch):
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_kv_elastic as kve

    assert "cs.on_rows(mn, tables.tier_of, tables.cpu_row)" in inspect.getsource(fc.ExecutorObserver.counts_all)
    assert "_obs.cold_source = _src" in inspect.getsource(kve)
    monkeypatch.setenv(cs.ENV, "0")
    monkeypatch.setattr(cs, "every_from_env", lambda default=16: 0)
    assert cs.from_kv(types.SimpleNamespace()) is None


# ------------------------------------------------------------------ review 817a1eca3 follow-ups
def _bench_world(L=48, E=512, R=256, cold=80, n_lent=20, seed=7):
    rng = np.random.default_rng(seed)
    R_ = types.SimpleNamespace
    rows = {l: [R_(_reserve=bool(r % 3)) for r in range(R)] for l in range(L)}
    tier_of = np.zeros((L, E), np.int32)
    cpu_row = np.full((L, E), -1, np.int32)
    heat = np.zeros((L, E), np.int32)
    lent = {}
    for l in range(L):
        es = rng.choice(E, size=cold, replace=False)
        tier_of[l, es] = TIER_CPU
        cpu_row[l, es] = rng.choice(R, size=cold, replace=False)
        heat[l, es] = rng.integers(1, 6, size=cold)
        lent[l] = {int(e): int(cpu_row[l, e]) for e in es[:n_lent]}
    copies = {l: frozenset({R - 1}) for l in range(L)}
    src = cs.ColdSource(rows_of=lambda l: rows.get(l), copy_rows=lambda: copies, lent=lambda: lent, every=1, per_line=10**9)
    return src, heat, tier_of, cpu_row, rows, lent


def _slow_classify(src, heat, tier_of, cpu_row, rows, lent, copies_of):
    """The per-layer reference (the 817a1eca3 form) for the bit-equal check of the vectorised pass."""
    out = {k: {"uniq": 0, "lk": 0} for k in cs.SOURCES}
    for l in range(heat.shape[0]):
        for e in range(heat.shape[1]):
            if heat[l, e] <= 0 or tier_of[l, e] != TIER_CPU:
                continue
            r = int(cpu_row[l, e])
            rl = rows.get(l) or []
            if not 0 <= r < len(rl):
                k = "unknown"
            elif e in (lent.get(l) or {}):
                k = "lent"
            elif r in copies_of(l):
                k = "copy"
            elif getattr(rl[r], "_reserve", False):
                k = "reserve"
            else:
                k = "cpu"
            out[k]["uniq"] += 1
            out[k]["lk"] += int(heat[l, e])
    return out


def test_cold_source_vectorised_pass_equals_the_reference_and_is_cheap(capsys):
    import time as _t

    src, heat, tier_of, cpu_row, rows, lent = _bench_world()
    want = _slow_classify(src, heat, tier_of, cpu_row, rows, lent, lambda l: {255})
    assert src.classify(heat, tier_of, cpu_row) == want
    assert src.rebuilds == {"rows": 1, "lent": 1}
    ts = []
    for _ in range(60):
        t0 = _t.perf_counter()
        src.classify(heat, tier_of, cpu_row)
        ts.append((_t.perf_counter() - t0) * 1e3)
    ts.sort()
    med, p90 = ts[len(ts) // 2], ts[int(len(ts) * 0.9)]
    with capsys.disabled():
        print(f"\nFORMHP-COLD-SOURCE bench L=48 E=512 R=256 cold=80 lent=20: warm classify med {med:.3f} ms p90 {p90:.3f} ms")
    assert src.rebuilds == {"rows": 1, "lent": 1}                   # warm: no table, no mask rebuilt
    assert med <= 0.3, f"warm classify {med:.3f} ms > 0.3 ms (round rule)"
    lent[0] = dict(lent[0])                                          # a lend changes the set: the sample that rebuilds the mask
    lent[0][-1] = 0
    t0 = _t.perf_counter()
    src.classify(heat, tier_of, cpu_row)
    t_lent = (_t.perf_counter() - t0) * 1e3
    src._row_key = [None] * len(src._row_key)                        # every layer's rows re-read (a boot / arena change)
    t0 = _t.perf_counter()
    src.classify(heat, tier_of, cpu_row)
    t_rows = (_t.perf_counter() - t0) * 1e3
    with capsys.disabled():
        print(f"FORMHP-COLD-SOURCE bench: sample with lent-mask rebuild {t_lent:.3f} ms, with full row-kind rebuild {t_rows:.3f} ms")
    assert t_lent <= 1.0


def test_cold_source_caches_follow_object_identity():
    src, heat, tier_of, cpu_row, rows, lent = _bench_world(L=4, E=64, R=16, cold=8, n_lent=2)
    src.classify(heat, tier_of, cpu_row)
    rows[2] = list(rows[2])                         # another list object, same length: layer 2 re-read
    rows[2][0] = types.SimpleNamespace(_reserve=False)
    src.classify(heat, tier_of, cpu_row)
    assert src.rebuilds["rows"] == 2 and int(src._codes[2, 0]) == cs.C_CPU
    rows[1].append(types.SimpleNamespace(_reserve=True))  # the same list grew: re-read
    src.classify(heat, tier_of, cpu_row)
    assert src.rebuilds["rows"] == 3 and src._codes.shape[1] == 17
    new_e = next(int(e) for e in np.flatnonzero(tier_of[3] == TIER_CPU) if int(e) not in lent[3])
    lent[3][new_e] = 0                              # a lend adds a victim: counts change -> mask rebuilt
    src.classify(heat, tier_of, cpu_row)
    assert src.rebuilds["lent"] == 2
    lent.clear()                                    # the hand-back REPLACES the dict in production; a cleared one changes the counts too
    got = src.classify(heat, tier_of, cpu_row)
    assert src.rebuilds["lent"] == 3 and got["lent"]["uniq"] == 0


def test_peerskew_seat_samples_without_a_pair_do_not_leak_into_the_next_window():
    out = []
    sk = ps.LayerSkew(2, every_lines=1, emit=out.append)
    lone = {"legs": {"seat_layers": [0], "seat0": [10.0], "seat1": [20.0], "seat_n_layers": [0], "seat_n": [[10.0, None, None]]}}
    sk.feed([lone], None)
    sk.note_line()
    assert "seats=" not in out[-1]                                   # no spread sample: the two-seat form
    assert all(not d for dq in sk._sv for d in dq)                   # ...and the lone seat sample is gone with the window


def test_peer_roundclock_kind_is_the_card_and_the_kernel_its_own_field():
    assert rcm.card_kind("NVIDIA GeForce RTX 3080") == "rtx3080"
    assert rcm.card_kind("Tesla V100-PCIE-16GB") == "v100-pcie-16gb"
    assert rcm.card_kind(None) == "cpu"
    out = []
    rc = rcm.RoundClock(rank=1, seat=0, kind="rtx3080", kernel="marlin", every=1, layers=4, emit=out.append)
    rc.note_round(6, 1.0)
    assert out[0].startswith("FORMHP-PEER-ROUNDCLOCK rank=1 seat=0 kind=rtx3080 kernel=marlin rounds=1 ")
    assert " seat=0 kind=rtx3080 kernel=marlin active=1 " in out[1]


def test_static_note_observes_only_real_nack_events(env):
    from flliper.srt import feature_effect as fe

    drv = _driver(tier_class_table(4, static_seats=(2, 3)))
    f = fe.register("swap-static-seats", "static_nacks", 0.0, 0.0)
    before = len(f.samples.get("metric", []))
    sc.CascadeSwapDriver._ring_moves(drv, lambda seat: True)
    assert len(f.samples.get("metric", [])) == before                # a plan books no 0
    sc._static_note(drv, "nack", 0, nacks=2)
    assert f.samples.get("metric", [])[-1] == 2.0


def test_cold_source_round_path_only_snapshots_and_the_side_thread_classifies(monkeypatch, capsys):
    import time as _t

    from flliper.srt import feature_effect as fe

    got_fn = []
    monkeypatch.setattr(cs, "_side_alive", lambda: True)
    monkeypatch.setattr(fe, "add_collector", lambda fn: got_fn.append(fn))
    src, heat, tier_of, cpu_row, rows, lent = _bench_world()
    src.per_line = 1
    out = []
    src.emit = out.append
    want = src.classify(heat, tier_of, cpu_row)  # warm the tables like a running boot
    t0 = _t.perf_counter()
    assert src.on_rows(heat, tier_of, cpu_row) is None
    t_round = (_t.perf_counter() - t0) * 1e3
    with capsys.disabled():
        print(f"\nFORMHP-COLD-SOURCE round path with the side thread: {t_round:.3f} ms per sampled round (snapshot only)")
    assert t_round <= 0.3 and len(src._q) == 1 and got_fn == [src.drain] and not out
    tier_of[:] = 0                                  # the mirror is edited in place after the round: the snapshot keeps the round's view
    got_fn[0]()
    assert not src._q and len(out) == 1
    assert f" cold_uniq={sum(v['uniq'] for v in want.values())}.0/" in out[0]


def test_pass_split_separates_the_rounds_with_and_without_a_pass():
    from flliper.srt.layers.moe import formhp_peer_roundclock as RC

    s = RC.PassSplit()
    for ms in (10.0, 12.0, 11.0, 30.0):
        s.note(False, ms)
    for ms in (20.0, 25.0):
        s.note(True, ms)
    lines = s.lines(3, 7)
    assert len(lines) == 2
    on = [l for l in lines if " pass=on " in l][0]
    off = [l for l in lines if " pass=off " in l][0]
    assert "rank=3 episode=7 pass=on n=2 " in on and "n=4 " in off and "max_ms=30.000" in off and "max_ms=25.000" in on
    assert RC.PassSplit().lines(3) == [] and s.lines(3) == []          # nothing noted / cleared by the call
