"""formhp-bs32-hf7d5-1112 (hf6b 185511, 16 seats): the track zone's pinned host pages are a NAMED post of the pinned-host budget (CPU only, plain pytest, never -n).

The hold of 7 pairs pinned ~6 GiB of host NUMA pages (track zone, 864 MiB a pair) with no account; the next pinned consumers (``FORMHP-RESERVE-PIN`` cudaHostRegister, ``pin_memory()`` in
``_compute_mrope_positions``) then failed. ``mem_cache.pinned_host_budget`` is the existing registry (it SUMS, never caps): the seat runtime
registers ONE post, updated after every map / unmap job, one ``HOST-PIN`` line per change."""
from __future__ import annotations

import logging

import pytest

from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_statecache as S
from flliper.srt.mem_cache import pinned_host_budget as phb
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
PAIR_RANGES = [(0, 400 * MIB), (400 * MIB, 464 * MIB)]    # one track pair = 864 MiB in two ranges


def _state(mapped_track, mapped_hot=None):
    n = len(mapped_track)
    return {"floor": 3, "zones": {
        "hot": {"first": 4, "ids": 2 * n, "pairs": [[(0, 216 * MIB)]] * n, "mapped": list(mapped_hot or [True] * n), "kind": "dev"},
        "track": {"first": 100, "ids": 8 * n, "pairs": [PAIR_RANGES] * n, "mapped": list(mapped_track), "kind": "host"}}}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    FS.reset_for_tests()
    phb.clear_registered_posts()
    yield
    FS.reset_for_tests()
    phb.clear_registered_posts()


def _zone(monkeypatch, st):
    monkeypatch.setattr(S, "zone_state", lambda: st)


def test_1_the_bytes_are_the_mapped_host_pairs_only(monkeypatch):
    _zone(monkeypatch, _state([True, True, False, False], mapped_hot=[True] * 4))
    assert FS.track_pin_bytes() == 2 * 864 * MIB, "device pairs do not count, unmapped host pairs do not count"


def test_2_the_post_is_registered_updated_and_dropped_with_the_pairs(monkeypatch, caplog):
    st = _state([True] * 7)
    _zone(monkeypatch, st)
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        FS._track_pin_account()
    posts = {p.name: p for p in phb.registered_posts()}
    assert posts[FS._TRACK_PIN_POST].nbytes == 7 * 864 * MIB and posts[FS._TRACK_PIN_POST].flag == "NF_FORMB_SEATS"
    assert any("HOST-PIN track zone 6048 MiB" in r.getMessage() for r in caplog.records)
    st["zones"]["track"]["mapped"][:] = [True, True] + [False] * 5      # a shrink unmapped five pairs
    FS._track_pin_account()
    assert {p.name: p.nbytes for p in phb.registered_posts()}[FS._TRACK_PIN_POST] == 2 * 864 * MIB
    st["zones"]["track"]["mapped"][:] = [False] * 7
    FS._track_pin_account()
    assert FS._TRACK_PIN_POST not in {p.name for p in phb.registered_posts()}


def test_3_an_unchanged_figure_writes_no_second_line(monkeypatch, caplog):
    _zone(monkeypatch, _state([True, True]))
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        FS._track_pin_account()
        FS._track_pin_account()
    assert sum("HOST-PIN" in r.getMessage() for r in caplog.records) == 1


def test_4_the_budget_verdict_is_a_warning_only_never_a_raise(monkeypatch, caplog):
    _zone(monkeypatch, _state([True] * 7))
    monkeypatch.setattr(phb, "pinned_host_memory_bytes", lambda: (100 << 30, 2 << 30))       # 2 GiB pinnable left
    monkeypatch.setattr(phb, "pinned_host_reserve_bytes", lambda: 10 << 30)                  # below the 10 GiB OS reserve
    with caplog.at_level(logging.WARNING):
        FS._track_pin_account()
    assert any(phb.HOST_WARN_MARKER in r.getMessage() and "seat track zone" in r.getMessage() and "WARNING ONLY" in r.getMessage() for r in caplog.records)
    assert FS._TRACK_PIN_POST in {p.name for p in phb.registered_posts()}, "the post stands, nothing was refused or capped"


def test_5_no_zone_state_or_a_broken_budget_never_raises(monkeypatch):
    monkeypatch.setattr(S, "zone_state", lambda: None)
    FS._track_pin_account()
    assert FS.track_pin_bytes() == 0
    _zone(monkeypatch, _state([True]))
    monkeypatch.setattr(phb, "register_pinned_post", lambda p: (_ for _ in ()).throw(RuntimeError("boom")))
    FS._track_pin_account()


def test_6_every_job_end_keeps_the_account(monkeypatch):
    import inspect

    src = inspect.getsource(FS.SeatRuntime)
    assert src.count("_track_pin_account()") == 1 and src.index("_track_pin_account()") > src.index("_fe_fold(self)")
