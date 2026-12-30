# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-replywait-1125 (233): an EMPTY LEND reply slot is "not yet", not a refusal.

Z1D34 (632dbde29e): "episode=5 refused: peer regions not mapped: ValueError: FORMHP-PF2B-EPREG: reply slot empty (magic 0x0)" in
the second in which three of the four stage cards logged LENT -- the request went today's way (44.9 s instead of ~33)."""

import concurrent.futures as cf
import types

import pytest

from flliper.srt import formhp_pf2b_epreg as EPR
from flliper.srt import formhp_pf2b_exec as EX


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    EX.MAP_RETRY_STATS.update(again=0, mapped_late=0)
    monkeypatch.delenv(EX.MAP_RETRY_ENV, raising=False)
    monkeypatch.setattr(EX, "MAP_RETRY_STEP_S", 0.0)
    yield


def test_233_an_empty_slot_has_its_own_name_and_stays_a_value_error():
    with pytest.raises(EPR.ReplyEmpty, match="reply slot empty"):
        EPR.unpack_reply(bytes(EPR.LEASE_SLOT), 5)
    assert issubclass(EPR.ReplyEmpty, ValueError)
    raw = EPR.pack_reply(4, 1 << 20, {0: 4096})
    with pytest.raises(ValueError, match="reply of episode 4") as ei:
        EPR.unpack_reply(raw, 5)
    assert not isinstance(ei.value, EPR.ReplyEmpty)          # a foreign reply is refused at once


class _Pool:
    def __init__(self):
        self.jobs = []

    def submit(self, fn):
        f = cf.Future()
        self.jobs.append((fn, f))
        return f


def _run(monkeypatch, results):
    """An EpisodeRun stand-in whose side-thread map answers with ``results`` in turn (an exception is raised, a tuple returned)."""
    pool = _Pool()
    monkeypatch.setattr(EX, "_side_pool", lambda: pool)
    calls = []

    def host_map(cfg, lay, own, *, episode, ranks, bdfs=None):
        calls.append((int(episode), tuple(ranks)))
        r = results[len(calls) - 1]
        if isinstance(r, BaseException):
            raise r
        return r

    monkeypatch.setattr(EPR, "host_map", host_map)
    refused = []
    run = types.SimpleNamespace(episode=5, layout="lay", own="own", env=types.SimpleNamespace(boot=lambda: "cfg"), replies=None, maps=None,
                                windows=None, phase="mapwait", region_fut=None, _writers_v100={4: "0000:11:00.0"},
                                lease_log=types.SimpleNamespace(note=lambda *a: None), refuse=lambda why: refused.append(why),
                                _grant_ranks=lambda: [1, 2, 3, 4])
    run._map_again = types.MethodType(EX.EpisodeRun._map_again, run)
    return run, pool, calls, refused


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


def test_233_the_map_is_asked_again_and_the_episode_goes_on(monkeypatch, caplog):
    empty = EPR.ReplyEmpty("FORMHP-PF2B-EPREG: reply slot empty (magic 0x0)")
    ok = ({4: (1 << 20, {0: 0}, 1300)}, {4: "map"}, "windows")
    run, pool, calls, refused = _run(monkeypatch, [empty, ok])
    run.region_fut = _fail(empty)                           # the first map read v100b's slot before its reply stood
    with caplog.at_level("INFO"):
        assert EX.EpisodeRun._mapwait(run) is False
    assert refused == [] and run.phase == "mapwait" and len(pool.jobs) == 1
    assert any("LEND reply not there yet" in r.getMessage() and "try 1 of" in r.getMessage() for r in caplog.records)
    _step(pool)                                             # still empty
    assert EX.EpisodeRun._mapwait(run) is False and refused == [] and len(pool.jobs) == 1
    _step(pool)                                             # the reply stands
    assert EX.EpisodeRun._mapwait(run) is True
    assert run.phase == "arm" and run.windows == "windows" and refused == []
    assert calls == [(5, (1, 2, 3, 4)), (5, (1, 2, 3, 4))]
    assert EX.MAP_RETRY_STATS == {"again": 2, "mapped_late": 1}


def test_233_a_reply_that_never_comes_is_refused_after_the_bound(monkeypatch):
    empty = EPR.ReplyEmpty("FORMHP-PF2B-EPREG: reply slot empty (magic 0x0)")
    run, pool, calls, refused = _run(monkeypatch, [empty] * 32)
    run.region_fut = _fail(empty)
    n = 0
    while not refused and n < 64:
        assert EX.EpisodeRun._mapwait(run) is False
        if pool.jobs:
            _step(pool)
        n += 1
    assert len(refused) == 1 and "peer regions not mapped: ReplyEmpty" in refused[0]
    assert len(calls) == EX.MAP_RETRY_MAX


def test_233_every_other_fault_and_the_switch_refuse_at_once(monkeypatch):
    torn = ValueError("FORMHP-PF2B-EPREG: reply slot torn")
    run, pool, calls, refused = _run(monkeypatch, [])
    run.region_fut = _fail(torn)
    assert EX.EpisodeRun._mapwait(run) is False
    assert len(refused) == 1 and pool.jobs == [] and calls == []
    monkeypatch.setenv(EX.MAP_RETRY_ENV, "0")
    run, pool, calls, refused = _run(monkeypatch, [])
    run.region_fut = _fail(EPR.ReplyEmpty("FORMHP-PF2B-EPREG: reply slot empty (magic 0x0)"))
    assert EX.EpisodeRun._mapwait(run) is False
    assert len(refused) == 1 and pool.jobs == []
