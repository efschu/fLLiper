# SPDX-License-Identifier: Apache-2.0
"""formhp-idleloop-1112, review of f8aed89060 + e15359dd97: B (lane D's end reaches lane P's period-free wait) and D (the first launches of the swap engine and the swap /
lane-P torch ops happen before the first armed spin). CPU only. Every docstring names the MUTANT that turns the test red."""
from __future__ import annotations

import ctypes
import inspect
import logging
import os
import threading
import time
import types
import uuid

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_peer_graph as PG  # noqa: E402
from flliper.srt import formhp_peer_warm as PWM  # noqa: E402
from flliper.srt import formhp_peerwake as W  # noqa: E402
from flliper.srt import formhp_worker_forward as FW  # noqa: E402
from flliper.srt.layers.moe import formhp_lane as L  # noqa: E402
from test_formhp_idleloop_events_1112 import _Lp, _bufs, _rt, _until, _wake  # noqa: E402,F401


@pytest.fixture(autouse=True)
def _clean():
    W.reset_for_tests()
    yield
    W.reset_for_tests()


# ------------------------------------------------------------------------------------------------------------------------------ B
def test_1_lane_d_ending_releases_lane_p_without_the_join_timeout():
    """Lane D ends by its own exception: ``stop_p`` must reach lane P's idle armed round (waiting without a period) -- it fires the stop hooks, the round is released with soft IDLE,
    lane P's loop sees ``p_stop`` and ends, the join returns in well under the 10 s timeout. MUTANT: stop_p only sets the Event (the pre-fix code) -> lane P stays in lp.wait(FOREVER)
    and the join runs out its 10 s (here: the thread is still alive after stop_p returned)."""
    pw, rg = _wake()
    mir, st = _bufs()
    rt = _rt(mir, st)
    rt._idle_wd = None
    lanes = object.__new__(L.PeerLanes)
    lanes.p_error = None
    lanes.p_error_hooks, lanes.p_stop_hooks = {}, {}
    lanes.p_stop = threading.Event()
    rt.peer = types.SimpleNamespace(lanes=lanes)
    rt._cpp_round = (7, 2, True)
    rt._hook_wake_closed()
    assert id(rt) in lanes.p_stop_hooks
    lp = _Lp(mir)

    def lane_p():
        rt._run_cpp_wait_events(lp, 1, time.monotonic(), idle=True, live=None, host=0, seq0=7, want=2)
        assert lanes.p_stop.is_set()          # the serve loop's stop() is evaluated after the released round

    t = threading.Thread(target=lane_p, daemon=True)
    t.start()
    lanes.p_thread = t
    time.sleep(0.2)
    assert t.is_alive()
    t0 = time.monotonic()
    L.PeerLanes.stop_p(lanes, timeout_s=5.0)
    assert not t.is_alive() and time.monotonic() - t0 < 2.0, "lane P was not woken by stop_p: the join ran into its timeout"
    assert mir[0] == PG.soft_word(PG.SOFT_IDLE, 7)
    pw.close()


def test_2_stop_p_fires_the_hooks_and_pokes_the_wake_and_never_raises():
    """stop_p calls every registered stop hook, pokes the peer wake with stop, and a raising hook neither stops the others nor stop_p. MUTANT: the poke / the isolation dropped."""
    pw, rg = _wake()
    W._PEER = pw
    lanes = object.__new__(L.PeerLanes)
    lanes.p_stop_hooks, lanes.p_stop = {}, threading.Event()
    lanes.p_thread = None
    hit = []
    lanes.p_stop_hooks["a"] = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    lanes.p_stop_hooks["b"] = lambda: hit.append(1)
    L.PeerLanes.stop_p(lanes, timeout_s=0.1)
    assert hit == [1] and lanes.p_stop.is_set() and pw.stop_pending
    pw.close()


def test_3_the_runtime_registers_its_wake_stop_as_a_lane_stop_hook():
    """Source pin: ``_hook_wake_closed`` registers ``_wake_stop`` in ``p_stop_hooks`` as well as in ``p_error_hooks``. MUTANT: only the error hook."""
    src = inspect.getsource(PG.FormhpPeerGraphRuntime._hook_wake_closed)
    assert 'getattr(lanes, "p_stop_hooks", None)' in src and "hooks[id(self)] = self._wake_stop" in src


# ------------------------------------------------------------------------------------------------------------------------------ D
def test_4_the_warm_round_runs_after_warm_gate_before_lane_p_and_before_the_first_round():
    """serve_forever: warm_gate < warm_first_launches < lanes.start_p < serve_round. MUTANT: the warm round after the lane start / after the first round (the swap engine's first
    kernels would load next to the armed spin)."""
    src = inspect.getsource(FW.FormhpPeerRuntime.serve_forever)
    i = [src.index(x) for x in ("warm_gate(", "warm_first_launches(", "lanes.start_p(", "self.serve_round(")]
    assert i == sorted(i), i


def test_5_the_torch_ops_round_covers_the_swap_and_lane_p_op_groups():
    """``torch_ops`` runs the byte gathers / scatters, the copies, the where+isfinite rule and the fills / casts (CPU here, the same list on CUDA), and returns its groups. MUTANT: a
    group dropped."""
    done = PWM.torch_ops("cpu")
    assert done == ["bytes_index", "bytes_copy", "where_isfinite", "fill_zero_cast"]


def test_6_the_ops_the_swap_paths_use_are_in_the_warm_list():
    """Source pin: the ops of formhp_swap_cascade's gathers / scatters (index_select, index_copy_, where + isfinite) are named in ``torch_ops``. MUTANT: one removed from the warm
    round while the swap path still uses it."""
    src = inspect.getsource(PWM.torch_ops)
    for tok in ("index_select", "index_copy_", "torch.isfinite", "torch.where", "pin_memory", "fill_", "zero_", "torch.cat"):
        assert tok in src, tok


def test_7_the_swap_engine_open_is_waited_for_before_serving(monkeypatch):
    """``wait_swap_engine``: ready when the engine exists; a still-opening engine is joined (bounded) and reported ready when it lands, "late" when not; a failed one "failed"; off when
    switched off. MUTANT: no join (an engine that opens after the first spin has its selftest kernels load beside it) -> "late" for an engine that would have been ready."""
    from flliper.srt.layers.moe import formhp_swap_engine as se

    monkeypatch.setattr(se, "_ENGINES", {})
    monkeypatch.setattr(se, "_FAILED", {})
    monkeypatch.setattr(se, "_OPENING", {})
    monkeypatch.setattr(se, "enabled", lambda: True)
    key = ("cuda", 3)

    def opener():
        time.sleep(0.15)
        se._ENGINES[key] = 1

    th = threading.Thread(target=opener)
    monkeypatch.setattr(se, "_start", lambda k: (th.start(), th)[1])
    assert PWM.wait_swap_engine(3, 5.0) == "ready"
    se._ENGINES.clear()
    th2 = threading.Thread(target=lambda: time.sleep(0.5))
    monkeypatch.setattr(se, "_start", lambda k: (th2.start(), th2)[1])
    assert PWM.wait_swap_engine(3, 0.05) == "late"
    th2.join()
    se._FAILED[key] = "x"
    assert PWM.wait_swap_engine(3, 0.05) == "failed"
    monkeypatch.setattr(se, "enabled", lambda: False)
    assert PWM.wait_swap_engine(3, 0.05) == "off"


def test_8_off_and_no_cuda_states_are_named_and_never_raise(monkeypatch):
    """Switch 0 -> state off, no work; no CUDA -> "no-cuda". MUTANT: the switch ignored / an exception out."""
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_WARM", "0")
    assert PWM.warm_first_launches("cpu")["state"] == "off"
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_WARM")
    assert PWM.enabled() is True
    assert PWM.warm_first_launches("cpu")["state"] == "no-cuda"


def test_9_the_warm_round_waits_for_the_swap_engine_then_runs_the_ops(monkeypatch):
    """With a (stubbed) CUDA device ``warm_first_launches`` awaits the swap engine FIRST (bounded by the wait setting), then runs the torch ops, and reports state warm with both.
    MUTANT: the engine wait dropped (swap stays None / "skipped")."""
    import contextlib

    calls = []
    monkeypatch.setattr(PWM, "_device_index", lambda d: 0)
    monkeypatch.setattr(torch_mod(), "is_available", lambda: True)
    monkeypatch.setattr(PWM.torch.cuda, "device", lambda i: contextlib.nullcontext())
    monkeypatch.setattr(PWM, "wait_swap_engine", lambda dev, t: calls.append(("swap", dev, t)) or "ready")
    monkeypatch.setattr(PWM, "torch_ops", lambda d: calls.append(("ops", str(d))) or ["x"])
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_WARM_WAIT_S", "7")
    frees = iter([(10000 << 20, 20000 << 20), (9750 << 20, 20000 << 20)])
    monkeypatch.setattr(PWM.torch.cuda, "mem_get_info", lambda *a, **k: next(frees))
    st = PWM.warm_first_launches("cuda:0", who="t")
    assert st["state"] == "warm" and st["swap"] == "ready" and st["ops"] == ["x"]
    assert calls == [("swap", 0, 7.0), ("ops", "cuda:0")]
    assert (st["free_before_mib"], st["free_after_mib"], st["delta_mib"]) == (10000.0, 9750.0, 250.0)   # review: the driver free memory (NVML-free) before and after, for the booking


def torch_mod():
    return PWM.torch.cuda


# ------------------------------------------------------------------------------------------------------------------------------ the IDLE edge's tick count as a boot variable
def _sleeper_with(monkeypatch, value):
    from flliper.srt.managers.scheduler_components import idle_sleeper as S

    if value is None:
        monkeypatch.delenv(S.RING_TICKS_ENV, raising=False)
    else:
        monkeypatch.setenv(S.RING_TICKS_ENV, value)
    sl = S.IdleSleeper(sockets=[])
    sl.poller = types.SimpleNamespace(poll=lambda ms: [])
    sl.enable_peer_ring()
    return S, sl


def test_20_the_ring_tick_variable_defaults_to_160_and_parses_strictly(monkeypatch, caplog):
    """Unset / empty -> 160 (UNCHANGED behaviour); an integer >= 1 -> that; a non-number or < 1 -> the default WITH a warning. MUTANT: another default / a bad value accepted silently."""
    from flliper.srt.managers.scheduler_components import idle_sleeper as S

    assert S.IDLE_RING_AFTER_TICKS == 160 and S.ring_ticks({}) == 160 and S.ring_ticks({S.RING_TICKS_ENV: ""}) == 160
    assert S.ring_ticks({S.RING_TICKS_ENV: "33"}) == 33 and S.ring_ticks({S.RING_TICKS_ENV: " 7 "}) == 7
    with caplog.at_level(logging.WARNING, logger=S.logger.name):
        for bad in ("0", "-5", "abc", "2.5"):
            assert S.ring_ticks({S.RING_TICKS_ENV: bad}) == 160
    assert len([r for r in caplog.records if S.RING_TICKS_ENV in r.getMessage()]) == 4


def test_21_the_idle_edge_follows_the_variable_and_the_default_behaves_as_before(monkeypatch):
    """With the variable at 33 IDLE rings at the 34th idle iteration (nothing before, once); unset it rings at the 161st, exactly as before. The no-batch edge follows (8x). MUTANT: the
    constant used instead of the per-sleeper value."""
    rec = _Rec()
    monkeypatch.setattr(W, "_RINGER", rec)
    S, sl = _sleeper_with(monkeypatch, "33")
    for _ in range(33):
        sl.maybe_sleep()
    assert rec.codes == []
    sl.maybe_sleep()
    assert rec.codes == [W.CODE_IDLE]
    sl.reset()
    rec3 = _Rec()
    monkeypatch.setattr(W, "_RINGER", rec3)
    S, sl3 = _sleeper_with(monkeypatch, "33")
    for _ in range(8 * 33):
        sl3.reset(no_batch=True)
    assert rec3.codes == []                          # the no-batch edge is 8 x the variable
    sl3.reset(no_batch=True)
    assert rec3.codes == [W.CODE_IDLE]
    rec2 = _Rec()
    monkeypatch.setattr(W, "_RINGER", rec2)
    S, sl2 = _sleeper_with(monkeypatch, None)
    for _ in range(160):
        sl2.maybe_sleep()
    assert rec2.codes == []
    sl2.maybe_sleep()
    assert rec2.codes == [W.CODE_IDLE]
    sl2.reset()                                    # a batch: BUSY follows the edge exactly once (the unchanged default behaviour of 7208da870d)
    assert rec2.codes == [W.CODE_IDLE, W.CODE_BUSY]


class _Rec:
    def __init__(self):
        self.codes = []

    def ring(self, code):
        self.codes.append(code)
        return 1

    def announce(self):
        pass
