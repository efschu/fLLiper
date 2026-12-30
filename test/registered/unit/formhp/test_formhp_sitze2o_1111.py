# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2-1111 live int13b (1) (boot, 530x ``FORMHP-SEATS MAP FAILED ... cuMemCreate(host NUMA 24 MiB) CUDA_ERROR_OUT_OF_MEMORY``, the host had
2 GB available, no seat pair above the floor of 2 seats mapped): the TRACK zone is pinned host NUMA pages. Two things in the seat path itself, nothing about host-RAM rules
(host RAM is no refusal reason, nobody pre-checks it): (1) ``StateCacheOps.map_pair`` maps the HOST side first -- a host failure costs no VRAM (before: the pair's hot
VRAM was mapped, zeroed and unmapped again on every retry); a hot failure after the track went in still gives the track back (whole or absent). (2) the MAP FAILED line names
the physical failure and ``stats['map_failed_host']`` counts it; every other failure keeps its line byte-equal."""

from __future__ import annotations

import logging

import pytest

from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_statecache as S
from test_formhp_seats_dyn_1109 import _born_zoned
from test_formhp_sitze2a_1111 import _world  # noqa: F401


@pytest.fixture(autouse=True)
def _clean_zone_state():
    S._STATE.clear()
    yield
    S._STATE.clear()


class _FailDriver:
    """FakeDriver of the statecache tests with a failing side: ``fail_host`` -> cuMemCreate(host NUMA) raises; ``fail_dev`` -> the device create raises."""

    @staticmethod
    def wrap(drv, *, fail_host=False, fail_dev=False):
        real = drv.create

        def create(size, device, loc):
            if (fail_host and not device) or (fail_dev and device):
                raise S.StateCacheError(f"FORMHP-STATECACHE: cuMemCreate({'device' if device else 'host NUMA'} {size >> 20} MiB) failed: CUresult 2 CUDA_ERROR_OUT_OF_MEMORY")
            return real(size, device, loc)

        drv.create = create
        return drv


def _device_creates(drv, since):
    return [c for c in drv.calls[since:] if c[0] == "create" and c[2]]


def test_a_a_host_failure_maps_no_vram_for_the_pair():
    drv, _t = _born_zoned(mapped=False)
    _FailDriver.wrap(drv, fail_host=True)
    ops = FS.StateCacheOps(None, driver=drv, zero=lambda p, n: None)
    n0 = len(drv.calls)
    with pytest.raises(S.StateCacheError, match="host NUMA"):
        ops.map_pair(0)
    assert _device_creates(drv, n0) == [], "the host side came first: not one VRAM page was created for a pair the host cannot back"
    z = S.zone_state()["zones"]
    assert z["hot"]["mapped"] == [False, False] and z["track"]["mapped"] == [False, False]


def test_b_a_hot_failure_after_the_track_gave_the_track_back_whole_or_absent():
    drv, _t = _born_zoned(mapped=False)
    _FailDriver.wrap(drv, fail_dev=True)
    ops = FS.StateCacheOps(None, driver=drv, zero=lambda p, n: None)
    with pytest.raises(S.StateCacheError, match="device"):
        ops.map_pair(0)
    z = S.zone_state()["zones"]
    assert z["hot"]["mapped"][0] is False and z["track"]["mapped"][0] is False, "a pair is whole or absent: the track that went in was unmapped again"
    assert [c for c in drv.calls if c[0] == "unmap"], "the track's ranges were really unmapped"


def test_c_a_good_pair_maps_both_zones_track_first():
    drv, _t = _born_zoned(mapped=False)
    ops = FS.StateCacheOps(None, driver=drv, zero=lambda p, n: None)
    n0 = len(drv.calls)
    assert ops.map_pair(0) > 0
    z = S.zone_state()["zones"]
    assert z["hot"]["mapped"][0] and z["track"]["mapped"][0]
    kinds = [c[2] for c in drv.calls[n0:] if c[0] == "create"]
    assert kinds[0] is False and kinds[-1] is True, "host (loc kind False) before device"


def test_d_the_map_failed_line_names_the_host_failure_and_counts_it_other_failures_stay_byte_equal(monkeypatch, caplog):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)
    def host_oom(p):
        raise S.StateCacheError("FORMHP-STATECACHE: cuMemCreate(host NUMA 24 MiB) failed: CUresult 2 CUDA_ERROR_OUT_OF_MEMORY")
    rt.mapper.ops.map_pair = host_oom
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt.want(9)
        rt.tick(0)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "MAP FAILED pairs=" in text and "[physical: the pinned HOST pages of the track zone" in text, text
    assert rt.stats["map_failed_host"] == 1 and rt.stats["map_failed"] == 1
    rt2, card2, log2, boss2 = _world(3000.0, monkeypatch=monkeypatch)
    def vram_oom(p):
        raise RuntimeError("cuMemCreate 739 MiB for pair %d: rc=-12" % p)
    rt2.mapper.ops.map_pair = vram_oom
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt2.want(9)
        rt2.tick(0)
    text2 = "\n".join(r.getMessage() for r in caplog.records)
    assert "MAP FAILED pairs=" in text2 and "physical" not in text2 and rt2.stats.get("map_failed_host", 0) == 0
