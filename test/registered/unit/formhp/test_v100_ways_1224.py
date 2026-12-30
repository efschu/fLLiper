# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-WAYS): parts of a recorded decode round turned off and on again while the server runs (layers/moe/formhp_ways, g_formhp_ways in formhp_xchg_kernels.cu).

The kernels are the real bodies in the host simulation, the backend is the one the boot binds (formhp_card_on_host_1223): what a switch does to the next round -- which way the tail goes, whether the put uses
what it asked for early -- and that the values and every word of the protocol stay the same."""
from __future__ import annotations

import ctypes
import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_card_on_host_1223 as coh  # noqa: E402
import test_formhp_graphclock_1026 as tg  # noqa: E402
import test_formhp_hostsplit_1029 as th  # noqa: E402
import test_formhp_qwen_seat_rows_1223 as T  # noqa: E402
import test_formhp_qwen_seat_rows_real_1223 as R  # noqa: E402
import test_v100_tail_quick_1224 as Q  # noqa: E402
from flliper.srt import formhp_graph_window as gw  # noqa: E402
from flliper.srt import formhp_graphclock as gc  # noqa: E402
from flliper.srt import formhp_pf2b_switches as sw  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt.layers.formhp_tolerance import tol_pair  # noqa: E402
from flliper.srt.layers.moe import formhp_door as D  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as ops  # noqa: E402
from flliper.srt.layers.moe import formhp_seat_rows as SR  # noqa: E402
from flliper.srt.layers.moe import formhp_ways as W  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

EARLY, QUICK = W.PARTS
world = tg.world


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    lib = T._build(str(tmp_path_factory.mktemp("ways")))
    assert W.bind(lib)
    return lib


@pytest.fixture(autouse=True)
def _env(sim, monkeypatch):
    monkeypatch.setenv(topo.PEER_CARDS_ENV, T.CARDS)
    for name in (SR.ENV, *W.PARTS):
        monkeypatch.delenv(name, raising=False)
    sim.formhp_xchg_ways(0, None)
    yield
    sim.formhp_xchg_ways(0, None)


def _said(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(W.MARK)]


# -- the word in the kernels --------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("partners", [2, 4])
def test_the_tail_goes_the_way_of_before_and_back(sim, partners):
    run = Q.tail_of(sim, partners)
    want = run(Q.scratch(partners))
    assert Q.was_quick(want)
    assert sim.formhp_xchg_ways(W.PARTS[QUICK][0], None) == 0
    old = run(Q.scratch(partners))
    assert not Q.was_quick(old) and Q.word(old, "ABORT") == 0 and tol_pair(want.t["total"], old.t["total"])[0] and Q.credits(old) == Q.credits(want)
    assert all(torch.equal(want.t[k], old.t[k]) for k in ("seat_ctl", "door_ctl")) and torch.equal(want.t["grid_ctl"][8:11], old.t["grid_ctl"][8:11])      # (GO is the other way's own)
    sim.formhp_xchg_ways(W.PARTS[EARLY][0], None)                                                      # the other part's bit is not its own
    assert Q.was_quick(run(Q.scratch(partners)))
    assert sim.formhp_xchg_ways(8, None) == 1, "a word nobody knows"


def _put(sim, rig, layer, no):
    rig.state[int(D.C["FORMHP_DSTATE_ROUND"])] = no
    none, zero = torch.full((rig.rows, R.TOPK), -1, dtype=torch.int32), torch.zeros(rig.rows, R.TOPK)
    rig.be.put_door_submit(layer, rig.h[layer].contiguous(), rig.ids[layer].contiguous(), rig.w[layer].contiguous(), none, zero)


def test_the_put_uses_what_it_asked_for_or_asks_again(sim, monkeypatch):
    """The state word WAIT_NS is zero where the early answer was taken, and the wait's own length where the door was asked behind the settle."""
    wns, abort = (int(D.C[f"FORMHP_DSTATE_{n}"]) for n in ("WAIT_NS", "ABORT"))
    with coh.card(monkeypatch):
        rig = R.Rig(coh.CardLib(sim))
        assert rig.bind() and rig.be.put_grid
        rig.be.door_ep.how = 0
        took = {}
        for no, off in enumerate((0, W.PARTS[EARLY][0], 0), start=1):
            sim.formhp_xchg_ways(off, None)
            rig._cpu_answers(no, 0)                                                                    # the layer before: nothing for the CPU, its answer lies there
            rig.be.door_ctl[0], rig.be.door_ctl[1] = 1, rig.rows
            rig.state[wns] = 77
            _put(sim, rig, 1, no)
            assert int(rig.state[abort]) == 0 and int(rig.be.door_ctl[0]) == 0
            took.setdefault(off, []).append(int(rig.state[wns]))
    assert took[0] == [0, 0] and took[W.PARTS[EARLY][0]][0] not in (0, 77)


# -- the switches ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_whole_rounds_while_the_switch_file_turns(sim, monkeypatch, caplog):
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        lib = coh.CardLib(sim)
        rig = R.Rig(lib)
        assert rig.bind() and rig.be.tail_quick and rig.be.ways.off() == []
        rig.be.door_early = True
        runtime = types.SimpleNamespace(backend=rig.be)
        tick = lambda: gw.FormhpGraphRuntime._seat_rows_tick(runtime)                                  # noqa: E731
        asked = []
        real = lib.formhp_xchg_ways
        rig.be.lib._lib.formhp_xchg_ways = lambda w, st: asked.append(w) or real(w, st)
        rig.be.lib.__dict__.pop("formhp_xchg_ways", None)
        said = 0
        for no, (env, names) in enumerate((({}, []), ({QUICK: "0"}, ["tail_quick"]), ({QUICK: "0", EARLY: "0"}, ["door_early", "tail_quick"]), ({EARLY: "0"}, ["door_early"]), ({QUICK: "1"}, [])), start=1):
            for k in W.PARTS:
                monkeypatch.setenv(k, env[k]) if k in env else monkeypatch.delenv(k, raising=False)
            tick(), tick()                                                                             # a second round with the same file asks for nothing
            assert rig.be.ways.off() == names, (env, names)
            assert tol_pair(rig.want(), rig.round(no)[0])[0]
            said += no > 1
            assert len(_said(caplog)) == said and (no == 1 or _said(caplog)[-1] == f"{W.MARK} from the next round on turned off: {','.join(names) or 'nothing'}")
        assert asked == [2, 3, 1, 0]


def test_a_part_the_boot_did_not_arm_is_named_and_a_refusal_changes_nothing(sim, monkeypatch, caplog):
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        rig = R.Rig(coh.CardLib(sim))
        assert rig.bind()
        rig.be.door_early = False                                                                     # this boot found no gain in it
        monkeypatch.setenv(EARLY, "0")
        monkeypatch.setenv(QUICK, "0")
        line = rig.be.ways.tick()
        assert line.endswith("turned off: tail_quick; not armed in this server, so there is nothing to turn off: door_early") and rig.be.ways.word == 2
        rig.be.ways.backend = types.SimpleNamespace(lib=types.SimpleNamespace(formhp_xchg_ways=lambda w, st: 46), tail_quick=True)
        monkeypatch.setenv(QUICK, "1")
        assert rig.be.ways.tick() is None and rig.be.ways.word == 2 and "the library said 46" in caplog.text


def test_an_older_library_has_no_switches(monkeypatch, caplog):
    old = types.SimpleNamespace(lib=types.SimpleNamespace(), stream_fn=lambda: 0)
    assert W.arm(old) is None
    gw.FormhpGraphRuntime._seat_rows_tick(types.SimpleNamespace(backend=types.SimpleNamespace(ways=None)))
    bad = types.SimpleNamespace(lib=types.SimpleNamespace(formhp_xchg_ways=lambda w, st: 3), stream_fn=lambda: 0)
    assert W.arm(bad) is None and "act at the boot only" in caplog.text


def test_the_switch_file_knows_the_names_and_the_clock_says_what_is_off(monkeypatch):
    assert set(W.PARTS) <= set(sw.NAMES)
    X, Dt = tg._table(4)
    for off, want in ((["door_early", "tail_quick"], "door_early,tail_quick"), ([], None)):
        c, lines = th._clock(monkeypatch)
        c.ways_off = lambda off=off: off
        c.xchg_trace.copy_(X)
        c.door_trace.copy_(Dt)
        c.before_replay()
        c.after_replay()
        assert gc.parse_clock_line(lines[0]).get("ways_off") == want


def test_the_real_wiring_gives_the_clock_the_switches(world, monkeypatch):
    class Backend:
        max_rows, ways = 4, None

        def __init__(self, exchange, spec, state_ptr, **kw):
            pass

    monkeypatch.delenv("FLLIPER_FORMHP_PEER_CARDS", raising=False)                                       # (that server has two partners)
    monkeypatch.setattr(ops, "CudaGraphBackend", Backend)
    g = tg.wiring.attach_graph_runtime(world().host, tg._Svc, device="cpu", deadline_ns=7)
    assert g.clock.ways_off() == []
    g.backend.ways = types.SimpleNamespace(off=lambda: ["tail_quick"])                                  # armed later than the clock
    assert g.clock.ways_off() == ["tail_quick"]
