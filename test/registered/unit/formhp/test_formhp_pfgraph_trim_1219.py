# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (p3): the Form B host prefill graphs of buckets the self-test turned off are given back -- the set is captured again
without them (formhp_pfgraph._build_guarded, FLLIPER_FORMHP_PFGRAPH_TRIM, default on).

Device 19.12. (Mistral Large 5, ``karte/prefill/boot_prefill1_0dcd320b9d_1219_201845.D.log``): ``captured buckets=[64, 96, 128,
192, 256, 384, 512] on=[64, 96, 128, 384]`` -- three buckets no pass ever replays, and the build's ONE graph pool kept the working set
of the largest (512): the host card's driver free MiB stood 148 below the same tree without the graphs (2428 against 2576,
graph-private 770 against 616), FORMHP-CHUNK-FIT cut the prefill chunks from 2136 to 1989 rows, a cold 58k prefill ran 3218-3263
instead of 3394 tok/s. CPU only (the runner is a stand-in; what is pinned is the build's decisions).

Pinned:
  * off buckets -> the first runner's graphs are dropped, the runner is unreachable BEFORE the release (gc + empty_cache), the ON set
    is captured again and only its numbers are asked again (``selftest(None)``: the gain is not measured twice);
  * every bucket on, no bucket on, the switch off: one capture as before;
  * a second capture that fails (raises, or passes no bucket) -> the FULL set again, never eager for that alone; eager only when the
    full set does not come up a second time either.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import gc
import logging
import types
import weakref

import pytest

from flliper.srt import formhp_pfgraph as pf
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

BUCKETS = (64, 96, 128, 192, 256, 384, 512)
ON = (64, 96, 128, 384)


@pytest.fixture
def quiet(monkeypatch):
    monkeypatch.setattr(pf, "_ledger", lambda: None)
    monkeypatch.setattr(pf, "cursor_snapshot", lambda: None)
    monkeypatch.delenv("FLLIPER_FORMHP_PFGRAPH_OOM_RETRY", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PFGRAPH_TRIM", raising=False)


def _runner(log, on=ON, fail_at=(), no_numbers_at=()):
    """A runner class: capture n (0-based) raises when n is in ``fail_at``; its self-test turns on ``on`` (first capture: by gain) or
    every captured bucket (a numbers-only self-test), none when n is in ``no_numbers_at``."""

    class Runner:
        made = 0

        def __init__(self, mr, buckets):
            self.n = Runner.made
            Runner.made += 1
            self.buckets = tuple(buckets)
            self.cleaned = False
            log.append(("capture", self.n, self.buckets))
            self.backend = types.SimpleNamespace(cleanup=self._cleanup)
            if self.n in fail_at:
                raise RuntimeError("CUDA error: an illegal memory access was encountered")
            self._pf_ok, self._pf_report = {}, []

        def _cleanup(self):
            self.cleaned = True
            log.append(("cleanup", self.n))

        def selftest(self, gain):
            log.append(("selftest", self.n, gain))
            for b in self.buckets:
                good = (b in on if gain is not None else True) and self.n not in no_numbers_at
                if good:
                    self._pf_ok[b] = "gain" if gain is not None else "numbers match"
                self._pf_report.append({"bucket": b, "prefix": 0, "on": good,
                                        "why": "gain +25%" if good else "no gain: replay 111.4 ms vs eager 117.0 ms (+5% < 10%)"})

    return Runner


def _free(seq):
    it = iter(seq)
    last = [0.0]

    def free(_mr):
        try:
            last[0] = float(next(it))
        except StopIteration:
            pass
        return last[0]

    return free


def test_off_buckets_give_their_graphs_back(monkeypatch, caplog, quiet):
    log = []
    cls = _runner(log)
    monkeypatch.setattr(pf, "_make_runner_class", lambda: cls)
    # free MiB: build start, before the attempt, after the capture (pool 742) | with every bucket, after the release, after the second capture
    monkeypatch.setattr(pf, "_free_mib", _free([4021, 4021, 3279, 3279, 4000, 3620, 3620]))
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        r = pf._build_guarded(object(), BUCKETS, "EAGER")
    assert isinstance(r, cls) and r.n == 1 and r.buckets == ON
    gain = pf.min_gain()
    assert log == [("capture", 0, BUCKETS), ("selftest", 0, gain), ("cleanup", 0), ("capture", 1, ON), ("selftest", 1, None)]
    t = caplog.text
    assert "FORMHP-PFGRAPH TRIM buckets [64, 96, 128, 192, 256, 384, 512] -> [64, 96, 128, 384]: the self-test turned [192, 256, 512] off" in t
    assert "no gain: replay 111.4 ms vs eager 117.0 ms" in t and "the working set of bucket 384, not of 512" in t
    # the captured line keeps the FIRST self-test's verdict on the buckets given back
    assert "FORMHP-PFGRAPH captured buckets=[64, 96, 128, 384] on=[64, 96, 128, 384] pool_mib=401.0" in t
    assert "selftest=PARTIAL(192: no gain: replay 111.4 ms vs eager 117.0 ms (+5% < 10%); 256: no gain" in t
    assert "FALLBACK" not in t and "TRIM failed" not in t


def test_the_first_runner_is_gone_before_its_pool_is_released(monkeypatch, quiet):
    """The pool returns to the driver only when no graph of it lives: the release (gc + empty_cache) must find the first runner unreachable."""
    log, refs, alive = [], [], []
    cls = _runner(log)
    orig_init = cls.__init__

    def init(self, mr, buckets):
        refs.append(weakref.ref(self))
        orig_init(self, mr, buckets)

    cls.__init__ = init

    def release():
        gc.collect()
        alive.append(refs[0]() is not None)

    monkeypatch.setattr(pf, "_make_runner_class", lambda: cls)
    monkeypatch.setattr(pf, "_free_mib", lambda m: 1000.0)
    monkeypatch.setattr(pf, "_release_after_failure", release)
    r = pf._build_guarded(object(), BUCKETS, "EAGER")
    assert r.n == 1 and alive == [False]


@pytest.mark.parametrize("case", ["all_on", "switch_off", "none_on"])
def test_one_capture_as_before(monkeypatch, caplog, quiet, case):
    log = []
    cls = _runner(log, on=BUCKETS if case == "all_on" else (() if case == "none_on" else ON))
    monkeypatch.setattr(pf, "_make_runner_class", lambda: cls)
    monkeypatch.setattr(pf, "_free_mib", lambda m: 1000.0)
    if case == "switch_off":
        monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH_TRIM", "0")
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        r = pf._build_guarded(object(), BUCKETS, "EAGER")
    assert [e for e in log if e[0] == "capture"] == [("capture", 0, BUCKETS)] and "TRIM" not in caplog.text
    if case == "none_on":
        assert r == "EAGER" and "FALLBACK eager: no bucket passed the self-test" in caplog.text and ("cleanup", 0) in log
    else:
        assert isinstance(r, cls) and r.n == 0 and ("cleanup", 0) not in log
        if case == "switch_off":
            assert "captured buckets=[64, 96, 128, 192, 256, 384, 512] on=[64, 96, 128, 384]" in caplog.text and "PARTIAL(192" in caplog.text


@pytest.mark.parametrize("case", ["raises", "no_numbers"])
def test_a_failed_second_capture_takes_the_full_set_again(monkeypatch, caplog, quiet, case):
    log = []
    cls = _runner(log, fail_at=(1,) if case == "raises" else (), no_numbers_at=(1,) if case == "no_numbers" else ())
    monkeypatch.setattr(pf, "_make_runner_class", lambda: cls)
    monkeypatch.setattr(pf, "_free_mib", lambda m: 1000.0)
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        r = pf._build_guarded(object(), BUCKETS, "EAGER")
    assert isinstance(r, cls) and r.n == 2 and r.buckets == BUCKETS          # the capture that worked, a second time
    assert [e for e in log if e[0] == "capture"] == [("capture", 0, BUCKETS), ("capture", 1, ON), ("capture", 2, BUCKETS)]
    assert ("selftest", 2, pf.min_gain()) in log
    t = caplog.text
    assert "FORMHP-PFGRAPH TRIM failed" in t and "the full set [64, 96, 128, 192, 256, 384, 512] again" in t
    assert ("illegal memory access" in t) if case == "raises" else ("no bucket of the second capture passed its numbers" in t)
    assert "captured buckets=[64, 96, 128, 192, 256, 384, 512] on=[64, 96, 128, 384]" in t and "FALLBACK" not in t
    if case == "no_numbers":
        assert ("cleanup", 1) in log                                          # the second capture's graphs do not stay either


def test_eager_only_when_the_full_set_fails_a_second_time_too(monkeypatch, caplog, quiet):
    log = []
    cls = _runner(log, fail_at=(1, 2))
    monkeypatch.setattr(pf, "_make_runner_class", lambda: cls)
    monkeypatch.setattr(pf, "_free_mib", lambda m: 1000.0)
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        r = pf._build_guarded(object(), BUCKETS, "EAGER")
    assert r == "EAGER"
    assert "FORMHP-PFGRAPH TRIM failed" in caplog.text
    assert "FALLBACK eager: the full set did not capture a second time either" in caplog.text


def test_switch_default_on(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFGRAPH_TRIM", raising=False)
    assert pf.trim_on()
    for v in ("0", "off", "false", "no"):
        monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH_TRIM", v)
        assert not pf.trim_on()
    monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH_TRIM", "1")
    assert pf.trim_on()


def test_a_bucket_too_dear_for_its_memory_is_given_back(monkeypatch, caplog, quiet):
    """qwen-uebertrag-1223: 512 rows are faster by 4 ms, but the pool would be 742 instead of 371 MiB -- 52 ms of a wide pass in experts."""
    log = []
    cls = _runner(log, on=BUCKETS)
    plain = cls.selftest

    def timed(self, gain):
        plain(self, gain)
        for r in self._pf_report:
            r["eager_ms"], r["graph_ms"] = 110.0, 106.0 if r["bucket"] > 256 else 80.0

    cls.selftest = timed
    cls._pf_publish_live = lambda self: log.append(("live", self.n, tuple(sorted(self._pf_ok))))
    monkeypatch.setattr(pf, "_make_runner_class", lambda: cls)
    monkeypatch.setattr(pf, "_free_mib", _free([4021, 4021, 3279, 3279, 4000, 3620, 3620]))
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        r = pf._build_guarded(object(), BUCKETS, "EAGER")
    assert r.n == 1 and r.buckets == (64, 96, 128, 192, 256) and ("live", 0, (64, 96, 128, 192, 256)) in log
    assert "the self-test turned [384, 512] off" in caplog.text and "MiB would hold experts" in caplog.text


def test_the_post_is_the_number_the_build_is_held_against(monkeypatch):
    """422B, 27.12.2026: the plan booked 160 MiB for graphs that take 830 from the card, and the line that is to tell held them against another function's 462."""
    import inspect

    from flliper.srt import formhp_pfgraph as pf
    from flliper.srt import formhp_plan as fp

    monkeypatch.setattr(fp, "_ml5_exl3_graph_pool_mib", lambda: fp.ML5_EXL3_GRAPH_POOL_MIB)
    assert fp.prefill_graph_pool_post_mib(512) == fp.ML5_EXL3_GRAPH_POOL_MIB >= 830
    monkeypatch.setattr(pf, "pfgraph_enabled", lambda: True)
    assert fp.host_post_pool_items_mib()["prefill graph pool"] == fp.prefill_graph_pool_post_mib(max(pf.configured_buckets()))
    monkeypatch.setattr(fp, "_ml5_exl3_graph_pool_mib", lambda: 0)
    assert fp.prefill_graph_pool_post_mib(512) == fp.prefill_graph_pool_mib(512) == 462
    src = inspect.getsource(pf)
    assert "prefill_graph_pool_post_mib(max(tried))" in src and "prefill_graph_pool_mib(max(" not in src
