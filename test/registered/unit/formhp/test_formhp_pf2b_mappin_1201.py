# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-mappin-1201 (444): the host's registration of a peer region that fails for HOST memory is "not yet", not a refusal.

Z1E71 (01c3a00fbc) 01.12.: "episode=4 refused: peer regions not mapped: Bar1Unavailable: cudaHostRegister -> cudaError 2
(CUDA-ERR-TOLERATED cudaHostRegister -> 2 (cudaErrorMemoryAllocation); the caller falls back; last error cleared)" at MemAvailable 2428 MiB;
3 s later the host account handed 1144 MiB back. A 785 842-token prefill went today's way: 309.1 s instead of 219."""

import concurrent.futures as cf
import types

import pytest

from flliper.srt import formhp_host_konto as HK
from flliper.srt import formhp_pf2b_epreg as EPR
from flliper.srt import formhp_pf2b_exec as EX
from flliper.srt.distributed.device_communicators.barlink_bar1 import Bar1Unavailable

MEASURED = ("cudaHostRegister -> cudaError 2 (CUDA-ERR-TOLERATED cudaHostRegister -> 2 (cudaErrorMemoryAllocation); the caller falls back; "
            "last error cleared)")
OK = ({1: (1 << 20, {0: 0}, 1300), 2: (1 << 20, {0: 0}, 1300)}, {1: "map", 2: "map"}, "windows")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    EX.PIN_RETRY_STATS.update(again=0, mapped_late=0, freed_mib=0)
    EX.MAP_RETRY_STATS.update(again=0, mapped_late=0)
    EX._PIN_INJECT["done"] = ""
    for k in (EX.PIN_RETRY_ENV, EX.PIN_RETRY_ROOM_ENV, EX.PIN_INJECT_ENV, EX.MAP_RETRY_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(EX, "PIN_RETRY_STEP_S", 0.0)
    yield
    EX._PIN_INJECT["done"] = ""


class _Pool:
    def __init__(self):
        self.jobs = []

    def submit(self, fn):
        f = cf.Future()
        self.jobs.append((fn, f))
        return f


def _run(monkeypatch, results):
    pool = _Pool()
    monkeypatch.setattr(EX, "_side_pool", lambda: pool)
    calls, asked = [], []

    def host_map(cfg, lay, own, *, episode, ranks, bdfs=None):
        calls.append((int(episode), tuple(ranks)))
        r = results[len(calls) - 1]
        if isinstance(r, BaseException):
            raise r
        return r

    monkeypatch.setattr(EPR, "host_map", host_map)
    monkeypatch.setattr(HK, "konto", lambda: types.SimpleNamespace(make_room=lambda need, why="": (asked.append((int(need) >> 20, why)), 1144 << 20)[1]))
    refused = []
    run = types.SimpleNamespace(episode=4, layout="lay", own="own", env=types.SimpleNamespace(boot=lambda: "cfg"), replies=None, maps=None,
                                windows=None, phase="mapwait", region_fut=None, _writers_v100={},
                                lease_log=types.SimpleNamespace(note=lambda *a: None), refuse=lambda why: refused.append(why),
                                _grant_ranks=lambda: [1, 2])
    run._map_again = types.MethodType(EX.EpisodeRun._map_again, run)
    run._map_again_pin = types.MethodType(EX.EpisodeRun._map_again_pin, run)
    return run, pool, calls, refused, asked


def _fail(exc):
    f = cf.Future()
    f.set_exception(exc)
    return f


def _step(pool):
    fn, f = pool.jobs.pop(0)
    try:
        f.set_result(fn())
    except BaseException as exc:  # noqa: BLE001 -- the side thread's future carries it
        f.set_exception(exc)


def test_444_only_the_measured_error_is_a_host_pin_failure():
    assert EX.is_host_pin_oom(Bar1Unavailable(MEASURED)) is True
    assert EX.is_host_pin_oom(Bar1Unavailable("no static BAR1 on 0000:19:00.0")) is False          # another refusal of the mapping
    assert EX.is_host_pin_oom(Bar1Unavailable("cudaHostRegister -> cudaError 1 (cudaErrorInvalidValue)")) is False
    assert EX.is_host_pin_oom(RuntimeError(MEASURED)) is False                                    # not the mapping's error
    assert EX.is_host_pin_oom(EPR.ReplyEmpty("reply slot empty")) is False


def test_444_room_is_asked_and_the_map_runs_again(monkeypatch, caplog):
    oom = Bar1Unavailable(MEASURED)
    run, pool, calls, refused, asked = _run(monkeypatch, [oom, OK])
    run.region_fut = _fail(oom)                             # the first map: the registration failed for host memory
    with caplog.at_level("WARNING"):
        assert EX.EpisodeRun._mapwait(run) is False
    assert refused == [] and run.phase == "mapwait" and len(pool.jobs) == 1 and asked == []     # nothing is asked on the scheduler thread
    assert "MAP-PIN-RETRY: the host could not register a peer region" in caplog.text and "try 1 of 4" in caplog.text
    _step(pool)                                             # the side thread: room, wait, the map -- fails once more
    assert asked == [(2048, "pf2b episode 4: the host registration of a peer region failed (try 1)")]
    assert EX.EpisodeRun._mapwait(run) is False and refused == [] and len(pool.jobs) == 1
    _step(pool)                                             # the map stands
    with caplog.at_level("WARNING"):
        assert EX.EpisodeRun._mapwait(run) is True
    assert run.phase == "arm" and run.windows == "windows" and refused == []
    assert calls == [(4, (1, 2)), (4, (1, 2))] and len(asked) == 2
    assert EX.PIN_RETRY_STATS == {"again": 2, "mapped_late": 1, "freed_mib": 2288}
    assert "MAP-PIN-RETRY: mapped at try 2" in caplog.text


def test_444_after_the_bound_and_with_the_switch_off_it_is_the_refusal_of_before(monkeypatch):
    oom = Bar1Unavailable(MEASURED)
    run, pool, calls, refused, asked = _run(monkeypatch, [oom] * 8)
    run.region_fut = _fail(oom)
    for _ in range(EX.PIN_RETRY_MAX):
        assert EX.EpisodeRun._mapwait(run) is False and refused == []
        _step(pool)
    assert EX.EpisodeRun._mapwait(run) is False
    assert len(refused) == 1 and refused[0].startswith("peer regions not mapped: Bar1Unavailable: cudaHostRegister") and pool.jobs == []
    assert len(calls) == EX.PIN_RETRY_MAX and len(asked) == EX.PIN_RETRY_MAX
    monkeypatch.setenv(EX.PIN_RETRY_ENV, "0")
    run2, pool2, _c, refused2, asked2 = _run(monkeypatch, [OK])
    run2.region_fut = _fail(oom)
    assert EX.EpisodeRun._mapwait(run2) is False and len(refused2) == 1 and pool2.jobs == [] and asked2 == []


def test_444_another_mapping_error_is_refused_at_once(monkeypatch):
    other = Bar1Unavailable("no static BAR1 on 0000:19:00.0")
    run, pool, calls, refused, asked = _run(monkeypatch, [OK])
    run.region_fut = _fail(other)
    assert EX.EpisodeRun._mapwait(run) is False
    assert refused == ["peer regions not mapped: Bar1Unavailable: no static BAR1 on 0000:19:00.0"] and pool.jobs == [] and asked == []


def test_444_the_room_asked_follows_its_switch(monkeypatch):
    assert EX.pin_retry_room_mib() == 2048
    monkeypatch.setenv(EX.PIN_RETRY_ROOM_ENV, "512")
    assert EX.pin_retry_room_mib() == 512
    monkeypatch.setenv(EX.PIN_RETRY_ROOM_ENV, "viel")
    assert EX.pin_retry_room_mib() == 2048


def test_444_a_tests_failed_registration_fires_once_before_its_time(monkeypatch):
    EX.map_pin_inject(now=100.0)                            # no switch: nothing
    monkeypatch.setenv(EX.PIN_INJECT_ENV, "200")
    with pytest.raises(Bar1Unavailable) as ei:
        EX.map_pin_inject(now=100.0)
    assert EX.is_host_pin_oom(ei.value) is True             # the retry takes it for the measured error
    EX.map_pin_inject(now=101.0)                            # once per value
    monkeypatch.setenv(EX.PIN_INJECT_ENV, "300")
    EX.map_pin_inject(now=300.0)                            # the time is over: a value left in the switch file lapses
    monkeypatch.setenv(EX.PIN_INJECT_ENV, "bald")
    EX.map_pin_inject(now=1.0)
