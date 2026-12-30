# SPDX-License-Identifier: Apache-2.0
"""formhp-pkge-1027 (package E): the Form B peer's round driver in C++ (formhp_csrc/formhp_peer_loop.{h,cpp}). CPU only.

Pinned here:
  * the library builds (g++ -Werror) and its structs match the ctypes mirrors;
  * the engine on its own (host-simulated stream, scripted programs): the round words land in d_state / the arm words before the arm
    graph, the body is launched on the started word (no Python in between), a soft ROWS decline is re-armed with the header's rows, every
    other end of the arm graph is ARM_ENDED with NO body queued, a failing driver call is named by op + code, busy / unknown rows refused;
  * end to end with the real kernel bodies (host simulation) and real peers: every round served through the engine is bit-identical to
    the dense reference AND to the Python driver; rows changes / prefill / a control record / idle release / stop behave like D2b, but a
    decline runs no layer of the round program (no drain) and the pre-arm is used every round;
  * FLLIPER_FORMHP_PEER_LOOP_CPP=0 and a load failure keep the Python driver (named line), unchanged.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import logging
import threading
import time

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_construct_wp11b as cw
import test_formhp_peergraph_1026 as tpg
import test_formhp_peerpipe_1026 as pp
from flliper.srt import formhp_peer_graph as pg
from flliper.srt.formhp_graph_guard import as_device_kernel
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_peerpipe_1026 import fabric_window_pointers, psim, world  # noqa: F401

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

LV = int(pg.C["FORMHP_DSTATE_LAST_VALUE"])


def _thread_cpu_s(tid: int) -> float:
    """utime + stime of one thread (Linux /proc), in seconds."""
    with open(f"/proc/{os.getpid()}/task/{int(tid)}/stat", encoding="utf-8") as f:
        parts = f.read().rsplit(")", 1)[1].split()
    return (int(parts[11]) + int(parts[12])) / os.sysconf("SC_CLK_TCK")


# ----------------------------------------------------------------------------------------------------------------------------------
# library
# ----------------------------------------------------------------------------------------------------------------------------------
def test_library_builds_and_the_structs_match_the_mirrors():
    L = pg.peer_loop_lib()
    import ctypes

    buf = (ctypes.c_uint64 * 8)()
    assert L.formhp_peer_loop_abi(buf, 8) == 8
    assert tuple(buf) == pg.loop_abi_expected()
    src = open(pg._loop_sources()[1], encoding="utf-8").read()
    assert "#define FORMHP_PEER_LOOP_SOFT_REASON 0x7Dull" in src and pg.SOFT_REASON == 0x7D
    assert "#define FORMHP_PEER_LOOP_SOFT_ROWS 1ull" in src and pg.SOFT_ROWS == 1
    for code, name in ((1, "SERVED"), (2, "ARM_ENDED"), (3, "ERROR")):
        assert f"#define FORMHP_PEER_LOOP_{name} {code}" in src
    for op in pg.LOOP_OPS:
        assert f" {op}\n" in src.split("// failing op")[1].split("// submit")[0]


# ----------------------------------------------------------------------------------------------------------------------------------
# the engine alone: scripted programs on the host-simulated stream
# ----------------------------------------------------------------------------------------------------------------------------------
class Bench:
    """The engine with CPU tensors for every address and scripted 'graphs' (what the device would do, without kernels)."""

    def __init__(self, *, spin_us=30):
        self.lib = pg.peer_loop_lib()
        self.drv = pg.HostSimDriver()
        z = lambda n: torch.zeros(n, dtype=torch.int64)  # noqa: E731
        self.mirror = z(16)  # [0] unused, [8] = the started word (64 B behind)
        self.snap, self.pre, self.dstate, self.arm_h = z(8), z(2), z(8), z(3)
        self.arm_d = torch.full((3,), -7, dtype=torch.int64)
        cfg = pg.LoopCfgC()
        cfg.stream, cfg.arm_event, cfg.body_event = self.drv.stream, self.drv.arm_event, self.drv.body_event
        cfg.started_addr = self.mirror.data_ptr() + 64
        cfg.snap_addr, cfg.pre_host, cfg.pre_dev = self.snap.data_ptr(), self.pre.data_ptr(), self.dstate.data_ptr()
        cfg.arm_host, cfg.arm_dev = self.arm_h.data_ptr(), self.arm_d.data_ptr()
        cfg.spin_ns = spin_us * 1000
        cfg.snap_abort_idx, cfg.snap_value_idx = pg.ST_ABORT, LV
        self.cfg = cfg
        self.loop = pg.PeerLoopCpp(self.lib, self.drv, cfg)
        self.log = []

    @property
    def started(self):
        return int(self.mirror[8])

    def set_started(self, v):
        self.mirror[8] = int(v)

    def register(self, rows, arm, body):
        self.loop.set_graph(rows, self.drv.register(arm), self.drv.register(body))

    def close(self):
        self.loop.close()


@pytest.fixture
def bench():
    made = []

    def make(**kw):
        b = Bench(**kw)
        made.append(b)
        return b

    yield make
    for b in made:
        b.close()


def _passing_arm(b, rows, delay=0.003):
    def arm():
        b.log.append(("arm", rows, int(b.dstate[0]), int(b.dstate[1]), tuple(int(x) for x in b.arm_d)))
        time.sleep(delay)  # the idle spin: the request arrives later
        b.set_started(int(b.dstate[0]) + 1)
        b.snap.copy_(b.dstate)

    return arm


def _body(b, rows):
    def body():
        b.log.append(("body", rows, b.started))
        b.snap.copy_(b.dstate)

    return body


def test_engine_copies_the_round_words_then_hands_off_on_the_started_word(bench):
    b = bench()
    b.register(3, _passing_arm(b, 3), _body(b, 3))
    b.dstate[1] = int(pg.DRY_WORD)  # a stale abort word must not survive into the arm
    assert b.loop.submit(41, 3, (128, 9, 192)) == 0
    res = b.loop.wait(5.0)
    assert res is not None and res.status == pg.LOOP_SERVED and res.rows == 3 and res.round == 41
    assert b.log[0] == ("arm", 3, 41, 0, (128, 9, 192))  # round + abort 0 + the three arm words were in before the arm graph ran
    assert b.log[1] == ("body", 3, 42)  # the body ran after the pass
    assert res.handoff in (1, 2) and res.t_armed_ns <= res.t_started_ns <= res.t_body_ns <= res.t_done_ns
    st = b.loop.stats()
    assert st["served"] == 1 and st["fast"] + st["late"] == 1 and st["commands"] == 1


def test_a_soft_rows_decline_is_rearmed_in_cpp_with_the_header_rows(bench):
    b = bench()

    def wrong_rows_arm():
        b.log.append(("arm", 2))
        rnd = int(b.dstate[0])
        b.snap.copy_(b.dstate)
        b.snap[pg.ST_ABORT] = pg.soft_word(pg.SOFT_ROWS, 7)
        b.snap[LV] = (7 << 32) | 3  # header seq 7, rows 3
        assert rnd == 5

    b.register(2, wrong_rows_arm, _body(b, 2))
    b.register(3, _passing_arm(b, 3, delay=0.0), _body(b, 3))
    assert b.loop.submit(5, 2, (-1, 0, -1)) == 0
    res = b.loop.wait(5.0)
    assert res.status == pg.LOOP_SERVED and res.rows == 3 and res.row_fixes == 1
    assert [e[0:2] for e in b.log] == [("arm", 2), ("arm", 3), ("body", 3)]
    assert b.log[1][3] == 0, "the re-arm resets the abort word (the soft ROWS word of the first arm)"


@pytest.mark.parametrize("code", [pg.SOFT_CTRL, pg.SOFT_CHUNKS, pg.SOFT_STOP])
def test_every_other_end_of_the_arm_graph_queues_no_body(bench, code):
    b = bench()

    def declining_arm():
        b.log.append(("arm",))
        b.snap.copy_(b.dstate)
        b.snap[pg.ST_ABORT] = pg.soft_word(code, 1)
        b.snap[LV] = (1 << 32) | 3

    b.register(3, declining_arm, _body(b, 3))
    assert b.loop.submit(0, 3, (-1, 0, -1)) == 0
    res = b.loop.wait(5.0)
    assert res.status == pg.LOOP_ARM_ENDED and res.handoff == 0 and res.rows == 3
    assert b.log == [("arm",)], "a declined arm must not queue the round program (no drain)"
    # rows decline for a row count no graph covers: ARM_ENDED too (Python declines to the eager loop)
    b.log.clear()

    def uncovered():
        b.log.append(("arm",))
        b.snap.copy_(b.dstate)
        b.snap[pg.ST_ABORT] = pg.soft_word(pg.SOFT_ROWS, 2)
        b.snap[LV] = (2 << 32) | 9

    b.register(4, uncovered, _body(b, 4))
    assert b.loop.submit(1, 4, (-1, 0, -1)) == 0
    res = b.loop.wait(5.0)
    assert res.status == pg.LOOP_ARM_ENDED and res.row_fixes == 0 and b.log == [("arm",)]


def test_an_idle_arm_spins_then_blocks_once_and_leaves_when_the_arm_graph_ends(bench):
    """formhp-idleloop-1112: the arm phase is a BOUNDED spin and then ONE blocking event wait -- no nap loop. An idle arm over 0.3 s: blocks == 1, spins bounded (not a function of
    the idle time), the engine thread burns ~no CPU while it sleeps. MUTANT: the nap loop is back (blocks stays 0, naps grow with the time) / no spin budget."""
    b = bench(spin_us=100)
    release = threading.Event()

    def idle_arm():
        release.wait(5.0)  # the mirror release (soft STOP) ends the device spin
        b.snap.copy_(b.dstate)
        b.snap[pg.ST_ABORT] = pg.soft_word(pg.SOFT_STOP, 0)

    b.register(1, idle_arm, _body(b, 1))
    assert b.loop.submit(3, 1, (-1, 0, -1)) == 0
    assert b.loop.wait(0.05) is None  # still armed: the Python side keeps its liveness checks
    tid = b.loop.stats()["tid"]
    time.sleep(0.1)                   # past the 100 us spin budget: the engine sleeps in the driver
    cpu0 = _thread_cpu_s(tid)
    time.sleep(0.3)
    cpu1 = _thread_cpu_s(tid)
    release.set()
    res = b.loop.wait(5.0)
    assert res.status == pg.LOOP_ARM_ENDED and res.blocks == 1 and res.spins > 0
    assert res.spins < 5_000_000, "the spin is bounded by cfg.spin_ns, not by the idle time"
    assert cpu1 - cpu0 < 0.03, f"the sleeping engine thread used {cpu1 - cpu0:.3f} s of CPU in 0.3 s"
    assert b.loop.stats()["blocks"] == 1


def test_a_request_inside_the_spin_budget_never_blocks_and_one_after_it_hands_off_late(bench):
    """A pass inside the spin budget: fast hand-off (handoff 1), blocks 0. A pass after the budget: the blocking wait ends with the arm graph, the started word is read right
    after it: handoff 2, blocks 1, and the body still runs. MUTANT: the budget ignored (always blocks) / the late path loses the started word (no body)."""
    b = bench(spin_us=300_000)         # a 0.3 s budget: the 3 ms arm below is inside it
    b.register(3, _passing_arm(b, 3, delay=0.003), _body(b, 3))
    assert b.loop.submit(1, 3, (-1, 0, -1)) == 0
    res = b.loop.wait(5.0)
    assert res.status == pg.LOOP_SERVED and res.handoff == 1 and res.blocks == 0
    b2 = bench(spin_us=50)             # a 50 us budget: the 30 ms arm is long past it
    b2.register(3, _passing_arm(b2, 3, delay=0.03), _body(b2, 3))
    assert b2.loop.submit(1, 3, (-1, 0, -1)) == 0
    res = b2.loop.wait(5.0)
    assert res.status == pg.LOOP_SERVED and res.handoff == 2 and res.blocks == 1
    assert [e[0] for e in b2.log] == ["arm", "body"]


def test_the_peer_loop_source_has_no_nap_and_the_arm_event_is_blocking_sync():
    """Source pins: the engine has no sleep / nap in its arm phase (no nanosleep, no nap config), the Python side builds the arm event with blocking=True, and the nap
    environment variables are gone. MUTANT: nanosleep / nap_ns back; the arm event non-blocking (the sync would spin a core)."""
    cpp = open(pg._loop_sources()[0], encoding="utf-8").read()
    hdr = open(pg._loop_sources()[1], encoding="utf-8").read()
    code = "\n".join(l.split("//")[0] for l in cpp.splitlines())
    cfg_struct = hdr.split("typedef struct FormhpPeerLoopCfg {")[1].split("} FormhpPeerLoopCfg;")[0]
    cfg_struct = "\n".join(l.split("//")[0] for l in cfg_struct.splitlines())
    for tok in ("nanosleep", "sleep_ns", "nap_ns", "nap_max_ns", "nap_grow_ns", "PR_SET_TIMERSLACK"):
        assert tok not in code and tok not in cfg_struct, tok
    assert "ops.event_synchronize(cfg.arm_event)" in code
    src = open(pg.__file__, encoding="utf-8").read()
    assert "self._arm_ev = torch.cuda.Event(blocking=True)" in src
    assert "FLLIPER_FORMHP_PEER_LOOP_NAP" not in src


def test_driver_failures_are_named_and_bad_submits_refused(bench):
    b = bench()
    b.loop.set_graph(2, 99999, 99998)  # not registered with the driver: cuGraphLaunch answers 400
    assert b.loop.submit(0, 2, (-1, 0, -1)) == 0
    res = b.loop.wait(5.0)
    assert res.status == pg.LOOP_ERROR and pg.LOOP_OPS[res.error_op].startswith("cuGraphLaunch (arm") and res.error_code == 400
    assert b.loop.submit(0, 7, (-1, 0, -1)) == -2  # no graph for 7 rows
    gate = threading.Event()
    b.register(1, lambda: (gate.wait(5.0), b.set_started(1)), _body(b, 1))
    assert b.loop.submit(0, 1, (-1, 0, -1)) == 0
    assert b.loop.submit(0, 1, (-1, 0, -1)) == -1  # busy until the result is taken
    gate.set()
    assert b.loop.wait(5.0).status == pg.LOOP_SERVED


def test_create_refuses_a_bad_config_by_name():
    lib = pg.peer_loop_lib()
    drv = pg.HostSimDriver()
    try:
        with pytest.raises(Exception, match="null event or address"):
            pg.PeerLoopCpp(lib, drv, pg.LoopCfgC())
    finally:
        drv.close()


# ----------------------------------------------------------------------------------------------------------------------------------
# end to end: real kernel bodies (host simulation), real peers, the engine on the host-simulated stream
# ----------------------------------------------------------------------------------------------------------------------------------
def attach_cpp(lib, w, *, rows=None, selftest=True):
    out = {}
    for r, peer in w.world.peers.items():
        plib = pp._peer_lib(lib, r)
        gr = pg.FormhpPeerGraphRuntime(peer, kernels_factory=lambda ep, _l=plib: pp.PrearmSimKernels(_l, ep, (8, 16)), rows=rows,
                                       prearm=True, peer_loop=True)
        assert gr.loop is not None, gr.loop_why
        assert not gr.arm_in_body
        gr.classify = (lambda layer, ids, _g=gr: tpg.ref_classify(_g, layer, ids))
        gr.peer.experts = as_device_kernel(gr.peer.experts)
        if selftest:
            ok, why = gr.prearm_selftest()
            assert ok, why
            assert "C++ loop" in why
            gr.prearm_ok = True
        peer.graph = gr
        out[r] = gr
    return out


def _stop(w, grs, budget=5.0):
    t0 = time.monotonic()
    w.world.stop.set()
    for t in w.world.threads:
        t.join(budget)
    dt = time.monotonic() - t0
    for g in grs.values():
        g.close_loop()
    return dt


def _body_layers_run(gr):
    return sum(1 for c in gr.kernels.calls if c == ("wait", 1))


def test_cpp_rounds_are_bit_identical_to_the_python_driver_and_prearmed_every_round(psim, world, fabric_window_pointers):
    outs = {}
    for mode in ("py", "cpp"):
        w = world(kind="swiglu")
        grs = pp.attach_prearmed(psim, w) if mode == "py" else attach_cpp(psim, w)
        o = []
        for rnd in range(5):
            o += w.forward(3)  # exact against the dense reference, layer by layer
        outs[mode] = o
        assert not w.world.errors
        if mode == "cpp":
            for gr in grs.values():
                assert tpg._settled(lambda g=gr: g.replays == 5), gr.replays
                assert gr.prearmed >= 4 and gr.arm_skipped == 0, (gr.prearmed, gr.soft_declines)
                st = gr.loop.stats()
                assert st["served"] == 5 and st["fast"] + st["late"] == 5 and st["errors"] == 0, st
                assert _body_layers_run(gr) == gr.replays
            _stop(w, grs)
    assert len(outs["py"]) == len(outs["cpp"]) and all(torch.equal(a, b) for a, b in zip(outs["py"], outs["cpp"]))


def test_rows_changes_are_fixed_in_cpp_and_prefill_declines_to_the_eager_loop(psim, world, fabric_window_pointers):
    w = world(kind="swiglu")
    grs = attach_cpp(psim, w)
    for T in (3, 3, 2, 2, 6, 3, 1, 4):  # 3 -> 2 and 6 -> 3 / 3 -> 1 / 1 -> 4: soft ROWS re-armed in C++; 6 = a prefill-size window
        w.forward(T)
    assert not w.world.errors
    for gr in grs.values():
        assert tpg._settled(lambda g=gr: g.replays + g.declined >= 8), (gr.replays, gr.declined)
        assert gr.loop.stats()["fixes"] >= 3, gr.loop.stats()
        assert gr.soft_declines["rows"] == 1, gr.soft_declines  # only the 6-row window (no program): covered guesses are fixed in C++
        assert gr.declined >= 1  # ... and the eager loop served it
        assert not gr.errors and gr.peer._cursor.broken is None
    dt = _stop(w, grs)
    assert dt < 4.0, "an idle armed spin must leave on stop"
    for gr in grs.values():
        assert gr.soft_declines["stop"] >= 1


def test_a_control_record_while_armed_declines_without_a_drain_and_stays_exact(psim, world, fabric_window_pointers):
    w = world(swap_cfg=cw.hot_cfg())
    grs = attach_cpp(psim, w)
    driver, parts = w.world.host.driver, w.world.host
    w.forward(3)
    w.forward(3)
    rep = None
    for _ in range(4):
        cw._skewed_round(w)
        rep = driver.step()
        if rep is not None and rep.programs:
            break
    assert rep is not None and rep.programs
    w.forward(3)
    w.forward(3)
    assert parts.control.acked() and cw._maps_equal(w)
    for gr in grs.values():
        assert gr.soft_declines["ctrl"] >= 1, gr.soft_declines
        assert gr.arm_worthwhile()  # the record share no longer turns the pre-arm off
        assert tpg._settled(lambda g=gr: _body_layers_run(g) == g.replays), (_body_layers_run(gr), gr.replays)
    assert not w.world.errors
    _stop(w, grs)
    w.close()


def test_an_idle_armed_round_is_released_and_served_classically_after(psim, world, fabric_window_pointers):
    w = world()
    grs = attach_cpp(psim, w)
    for gr in grs.values():
        gr.idle_release_s = 0.05
    w.forward(3)
    w.forward(3)
    time.sleep(0.4)
    for gr in grs.values():
        assert gr.soft_declines["idle"] >= 1, gr.soft_declines
    w.forward(3)
    w.forward(3)
    assert not w.world.errors and all(g.peer._cursor.broken is None for g in grs.values())
    _stop(w, grs)


def test_a_silent_host_mid_round_is_named_by_the_device_deadline(psim, world, fabric_window_pointers):
    from flliper.srt.layers.moe.formhp_exchange import FormhpPeerDeadline

    w = world(deadline_s=0.4)
    grs = attach_cpp(psim, w)
    tpg.host_round(w, 0, 3, upto=2)  # layers 0, 1 served (armed + handed off in C++); the host never sends layer 2
    assert tpg.wait_for(lambda: len(w.world.errors) >= 2), w.world.errors
    for e in w.world.errors:
        assert isinstance(e, FormhpPeerDeadline) and e.counterparty == 0, e
        assert "layer 2 of round 0" in str(e) and "device window" in str(e)
    _stop(w, grs)


def test_host_declared_gone_releases_an_engine_round_through_the_mirror(psim, world, fabric_window_pointers):
    from flliper.srt.layers.moe.formhp_exchange import FormhpPeerGone

    w = world(deadline_s=30.0)
    for r in (1, 2):
        w.world.exchanges[r].liveness = lambda rank: ("host pid 4242 is gone" if rank == 0 else None)
    grs = attach_cpp(psim, w)
    t0 = time.monotonic()
    tpg.host_round(w, 0, 2, upto=1)
    assert tpg.wait_for(lambda: len(w.world.errors) >= 2), w.world.errors
    assert time.monotonic() - t0 < 10.0  # far below the 30 s deadline: the mirror ended the spin, the engine answered
    for e in w.world.errors:
        assert isinstance(e, FormhpPeerGone) and e.counterparty == 0 and "host pid 4242 is gone" in str(e), e
    _stop(w, grs)


# ----------------------------------------------------------------------------------------------------------------------------------
# switch + fallback
# ----------------------------------------------------------------------------------------------------------------------------------
def test_switch_off_and_a_load_failure_keep_the_python_driver(psim, world, fabric_window_pointers, monkeypatch, caplog):
    w = world()
    peer = w.world.peers[min(w.world.peers)]
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_LOOP_CPP", "0")
    gr = pg.FormhpPeerGraphRuntime(peer, kernels_factory=lambda ep: pp.PrearmSimKernels(psim, ep, (8, 16)), prearm=True,
                                   loop_driver=pg.HostSimDriver())
    assert gr.loop is None and gr.loop_why == "off" and gr.arm_in_body
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_LOOP_CPP", "1")

    def broken(path=None):
        raise OSError("libformhp_peer_loop.so: cannot open shared object file")

    monkeypatch.setattr(pg, "peer_loop_lib", broken)
    with caplog.at_level(logging.WARNING, logger="flliper.formhp.peergraph"):
        gr2 = pg.FormhpPeerGraphRuntime(peer, kernels_factory=lambda ep: pp.PrearmSimKernels(psim, ep, (8, 16)), prearm=True,
                                        peer_loop=True)
    assert gr2.loop is None and gr2.arm_in_body and gr2.loop_why.startswith("library: OSError")
    assert any(pg.LOOP_FALLBACK_TAG + " (library)" in r.getMessage() for r in caplog.records)
    assert pg.peer_loop_enabled() is True
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_LOOP_CPP", "0")
    assert pg.peer_loop_enabled() is False
