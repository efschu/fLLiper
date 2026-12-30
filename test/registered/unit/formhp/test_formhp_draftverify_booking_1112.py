"""formhp-bs32-hf7d5-1112: the draft verify graph capture is booked from the SEAT COUNT, known at plan time (CPU only, plain pytest, never -n).

Boot 092534 (int11, 32 seats, dense ladder): ``PDFLIP-GRAPH-UPLOAD card_free_after`` fell 2589 -> 19 MiB over the draft verify capture (~2.57 GiB) against the 256 MiB booked
(``DRAFT_VERIFY_GRAPH_MIB``, measured at 8 seats). The booking is 256 up to 8 seats, + 96 MiB per seat above 8. The seat count the plan reads is the registered sampling-verify geometry
when set, else the launch's own ``max_running_requests`` (the geometry is registered AFTER the pools are sized, so it is 0 then), else the top rung of ``cuda_graph_bs_decode``.
After the first bs16 boot the real need is measured from ``card_free_after`` and ``DRAFT_VERIFY_GRAPH_PER_SEAT_ABOVE_8_MIB`` is set to it.
"""
from __future__ import annotations

import types

import pytest

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_plan as P
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_POST_POOL_RESERVE_MIB", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "0")            # (the tables of the penalties grow with the seats, too: test_formhp_penalties_1224 pins them)
    monkeypatch.setitem(CF._VERIFY_GEOM, "seats", 0)
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: types.SimpleNamespace(max_running_requests=None, cuda_graph_bs_decode=None))
    yield


def _args(monkeypatch, **kw):
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: types.SimpleNamespace(**kw))


@pytest.mark.parametrize("seats,mib", [(1, 256), (6, 256), (8, 256), (16, 1024), (32, 2560)])
def test_1_the_booking_is_256_up_to_8_seats_and_96_per_seat_above(seats, mib):
    assert P.draft_verify_graph_mib(seats) == mib


@pytest.mark.parametrize("seats,mib", [(8, 256), (16, 1024), (32, 2560)])
def test_2_the_registered_geometry_books_the_item_at_8_16_32_seats(monkeypatch, seats, mib):
    monkeypatch.setitem(CF._VERIFY_GEOM, "seats", seats)
    assert P.plan_seats() == seats
    assert P.host_post_pool_items_mib()["draft verify graph"] == mib


@pytest.mark.parametrize("seats,mib", [(8, 256), (16, 1024), (32, 2560)])
def test_3_geometry_still_0_at_plan_time_the_launchs_max_running_requests_counts(monkeypatch, seats, mib):
    """The reservation the review named: ``_VERIFY_GEOM["seats"]`` is 0 when the pools are sized -- the booking must NOT fall back to the 8-seat 256."""
    assert CF._VERIFY_GEOM["seats"] == 0
    _args(monkeypatch, max_running_requests=seats, cuda_graph_bs_decode=None)
    assert P.plan_seats() == seats
    assert P.host_post_pool_items_mib()["draft verify graph"] == mib


def test_4_without_max_running_requests_the_top_rung_of_the_ladder_counts(monkeypatch):
    _args(monkeypatch, max_running_requests=None, cuda_graph_bs_decode=[1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16])
    assert P.plan_seats() == 16 and P.host_post_pool_items_mib()["draft verify graph"] == 1024


def test_5_nothing_known_is_the_8_seat_booking_and_never_raises(monkeypatch):
    def boom():
        raise RuntimeError("no server args")

    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", boom)
    assert P.plan_seats() == 0 and P.host_post_pool_items_mib()["draft verify graph"] == 256


def test_6_the_pool_reserve_leaves_the_bigger_booking(monkeypatch):
    def rest():
        return P.host_post_pool_reserve_mib() - P.cxxloop_record_pool_mib()      # (the engine's recordings are more with more seats, too: test_formhp_recordings_book_1224)

    _args(monkeypatch, max_running_requests=8)
    r8 = rest()
    _args(monkeypatch, max_running_requests=16)
    r16 = rest()
    _args(monkeypatch, max_running_requests=32)
    r32 = rest()
    assert (r16 - r8, r32 - r8) == (768, 2304)


def test_7_the_registered_geometry_wins_over_the_args(monkeypatch):
    monkeypatch.setitem(CF._VERIFY_GEOM, "seats", 24)
    _args(monkeypatch, max_running_requests=32)
    assert P.plan_seats() == 24


def test_8_mutant_geometry_0_means_256_fixed_is_caught(monkeypatch):
    """MUTANT: ``seats = 0`` books the 8-seat 256 although the launch has 32 seats (the old patch's reservation). The same assertions as test 3 are red against it."""
    _args(monkeypatch, max_running_requests=32)
    monkeypatch.setattr(P, "plan_seats", lambda: int(CF._VERIFY_GEOM.get("seats", 0) or 0))
    assert P.host_post_pool_items_mib()["draft verify graph"] == 256 != 2560
