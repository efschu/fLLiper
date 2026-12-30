"""07.11. host-death root cause: faulthandler.dump_traceback_later's watchdog (thread name inherited: loop-iter-watch) walks the other threads' frames without
the GIL and died by SIGSEGV (tracefs: sig=11 code=1 comm=loop-iter-watch). The §77 IterStallWatch must NOT arm that timer by default; the env
switch FLLIPER_LOOP_ITER_FAULTHANDLER=1 arms it again (bisect only). CPU only."""

import faulthandler

from flliper.srt.managers.scheduler_components import loop_iter_slow as lis


def _watch(monkeypatch, env_val=None):
    if env_val is None:
        monkeypatch.delenv(lis.ITER_FH_ENV, raising=False)
    else:
        monkeypatch.setenv(lis.ITER_FH_ENV, env_val)
    w = lis.IterStallWatch(start_thread=False)
    w._armed_at = w.clock()   # an open, live iteration
    return w


def test_default_never_arms_the_faulthandler_timer(monkeypatch):
    calls = []
    monkeypatch.setattr(faulthandler, "dump_traceback_later", lambda *a, **k: calls.append((a, k)))
    w = _watch(monkeypatch)
    assert w.fh_enabled is False
    assert w.fh_tick() == "off"
    assert calls == [] and w.fh_armed == 0


def test_switch_on_arms_it_again(monkeypatch):
    calls = []
    monkeypatch.setattr(faulthandler, "dump_traceback_later", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr(faulthandler, "cancel_dump_traceback_later", lambda: None)
    w = _watch(monkeypatch, "1")
    assert w.fh_enabled is True
    assert w.fh_tick() == "armed"
    assert len(calls) == 1


def test_switch_parsing():
    assert lis.iter_fh_enabled({}) is False
    assert lis.iter_fh_enabled({lis.ITER_FH_ENV: "0"}) is False
    assert lis.iter_fh_enabled({lis.ITER_FH_ENV: "on"}) is True
