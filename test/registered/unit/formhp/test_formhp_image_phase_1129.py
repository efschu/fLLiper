# SPDX-License-Identifier: Apache-2.0
"""(381) formhp-image-phase-1129, step 1: the pure core of the image phase -- what the 5090 gives, who waits at the entry (CPU, no torch).

The numbers are the account of the 5090 in Z1E22 (29.11.: "FORMHP-VRAMBOSS KONTO card=0 ... frei=1119 ... posten={dense:10468,drafter:1382,
experten:14225,graphen:742,kv:3056,laufzeit:2958}"), the distributor's lend cap ("lend cap 12578 MiB"), the dense release of an episode
("FORMHP-PF2B-DENSEFREE release ... released=2600MiB", "reload ... ms=108.2") and the image server's measured peak at 1024 x 1024 (16.7 GB =
15927 MiB)."""
from __future__ import annotations

import pytest

from flliper.srt import formhp_image_phase as IP

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

FREE, LEND_CAP, DENSE_MIRROR, NEED_1024 = 1119.0, 12578.0, 2600.0, 15927.0


LAYER = 133.0      # one layer's dense weights (2653 MiB planned for the 20 stage layers of an episode)


def _sources(**kw):
    base = dict(lend_cap_mib=LEND_CAP, dense_mirror_mib=DENSE_MIRROR, dense_rest_mib=28 * LAYER, dense_layer_mib=LAYER, arena_rest_mib=2200.0,
                drafter_mib=1382.0, kv_mib=3056.0)
    base.update(kw)
    return IP.host_sources(**base)


def _without_the_file(srcs):
    """The state before (382): the other layers' dense weights have no way back."""
    return [IP.Source(s.name, s.mib, s.back_ms_per_gib, s.divisible, False if s.name == "dense-rest" else s.built, s.how, s.unit_mib) for s in srcs]


# ------------------------------------------------------------------------------------------------------------------------- what the card gives
def test_metal_without_the_spill_file_the_days_numbers_are_30_mib_short_and_the_plan_says_so_by_name():
    p = IP.plan_release(NEED_1024, FREE, _without_the_file(_sources()))
    assert [s.name for s in p.steps] == ["dense-mirrored", "experts-room"], "the cheaper way back first"
    assert p.mib_of("dense-mirrored") == 2600.0 and p.mib_of("experts-room") == 12578.0
    assert p.release_mib == 15178.0 and p.short_mib == pytest.approx(30.0) and p.ok is False
    line = p.line()
    assert "SHORT by 30 MiB: no phase is started" in line
    assert "named but not built: dense-rest 3724, experts-rest 2200, drafter 1382, kv 3056" in line
    assert {s.name for s in p.unbuilt} == {"dense-rest", "experts-rest", "drafter", "kv"}


def test_382_one_layers_dense_weights_from_the_file_close_the_gap():
    """(382): the third source is built -- the 30 MiB that are missing cost ONE layer (133 MiB), not all 28; it goes last (the dearest way back)."""
    p = IP.plan_release(NEED_1024, FREE, _sources())
    assert p.ok and [s.name for s in p.steps] == ["dense-mirrored", "experts-room", "dense-rest"]
    assert p.mib_of("dense-rest") == LAYER and p.release_mib == 2600.0 + 12578.0 + LAYER
    assert "-> fits" in p.line()
    file_ms = LAYER / 1024 * IP.DENSE_FILE_BACK_MS_PER_GIB
    assert p.steps[-1].back_ms == pytest.approx(file_ms) and file_ms < 60.0, "one layer back from the NVMe is tens of milliseconds"
    # a larger need takes more layers, in whole layers, and never more than there are
    q = IP.plan_release(NEED_1024 + 1000.0, FREE, _sources())
    assert q.ok and q.mib_of("dense-rest") == 8 * LAYER, "1030 MiB missing = 8 layers of 133"
    r = IP.plan_release(NEED_1024 + 3600.0, FREE, _sources())
    assert r.ok and r.mib_of("dense-rest") == 28 * LAYER
    s = IP.plan_release(NEED_1024 + 3800.0, FREE, _sources())
    assert not s.ok and s.mib_of("dense-rest") == 28 * LAYER and s.short_mib == pytest.approx(30.0 + 3800.0 - 28 * LAYER)


def test_an_unbuilt_source_is_never_planned():
    p = IP.plan_release(30000.0, FREE, _sources())
    assert {s.name for s in p.steps} == {"dense-mirrored", "experts-room", "dense-rest"}
    assert p.short_mib == pytest.approx(30000.0 + 400.0 - FREE - LEND_CAP - DENSE_MIRROR - 28 * LAYER)
    assert {s.name for s in p.unbuilt} == {"experts-rest", "drafter", "kv"}


def test_391_a_source_of_a_higher_rank_is_planned_after_every_cheaper_and_dearer_one():
    """The expert rows above a pass's ceiling are built since (391) and priced like the room -- but they are the decoding seats' hottest rows:
    rank 1 puts them behind the dense weights from the file although their way back is cheaper."""
    srcs = _sources(arena_rest_built=True)
    by = {s.name: s for s in srcs}
    assert by["experts-rest"].built and by["experts-rest"].rank == 1 and by["experts-rest"].back_ms_per_gib < by["dense-rest"].back_ms_per_gib
    p = IP.plan_release(NEED_1024 + 3600.0, FREE, srcs)
    assert [s.name for s in p.steps] == ["dense-mirrored", "experts-room", "dense-rest"], "what the three pay does not touch the rows"
    q = IP.plan_release(NEED_1024 + 3800.0, FREE, srcs)
    assert q.ok and [s.name for s in q.steps][-1] == "experts-rest" and q.mib_of("dense-rest") == 28 * LAYER
    assert q.mib_of("experts-rest") == pytest.approx(30.0 + 3800.0 - 28 * LAYER), "divisible: only what is missing"
    assert {s.name for s in q.unbuilt} == {"drafter", "kv"}


def test_a_divisible_source_gives_only_what_is_missing_an_indivisible_one_everything():
    """A smaller need: the dense block goes whole (2600), the room gives the rest and no row more, the file is not touched."""
    p = IP.plan_release(8000.0, FREE, _sources())
    assert p.ok and p.mib_of("dense-mirrored") == 2600.0 and p.mib_of("dense-rest") == 0.0
    assert p.mib_of("experts-room") == pytest.approx(8000.0 + 400.0 - FREE - 2600.0)
    assert p.back_ms == pytest.approx(2600.0 / 1024 * IP.DENSE_MIRROR_BACK_MS_PER_GIB + p.mib_of("experts-room") / 1024 * IP.ROOM_BACK_MS_PER_GIB)
    assert "-> fits" in p.line()


def test_what_fits_behind_the_free_bytes_releases_nothing():
    p = IP.plan_release(600.0, FREE, _sources())
    assert p.ok and p.steps == () and p.release_mib == 0.0
    q = IP.plan_release(FREE - 399.0, FREE, _sources())     # one MiB into the hard line: something must give
    assert q.ok and q.release_mib > 0.0


def test_empty_and_zero_sources_are_passed_over():
    p = IP.plan_release(5000.0, FREE, _sources(dense_mirror_mib=0.0))
    assert [s.name for s in p.steps] == ["experts-room"] and p.ok
    assert IP.plan_release(5000.0, 0.0, []).short_mib == 5400.0


def test_the_switch_and_the_share():
    assert IP.enabled() is True
    assert IP.max_images() == IP.MAX_IMAGES_DEFAULT


def test_the_switches_read_the_environment(monkeypatch):
    monkeypatch.setenv(IP.ENV, "0")
    assert IP.enabled() is False
    monkeypatch.setenv(IP.MAX_IMAGES_ENV, "3")
    assert IP.max_images() == 3
    monkeypatch.setenv(IP.MAX_IMAGES_ENV, "nonsense")
    assert IP.max_images() == IP.MAX_IMAGES_DEFAULT


# ------------------------------------------------------------------------------------------------------------------------- who waits at the entry
def test_an_image_request_waits_for_the_running_text_and_new_text_waits_behind_it():
    g = IP.EntryGate(max_images_per_phase=2)
    assert g.text_may_start()
    g.text_started()
    g.image_asks()
    assert g.image_may_start() is False, "the two phases never run together"
    assert g.text_may_start() is False, "a new text request must not overtake the waiting image request (it would starve)"
    g.text_waits()
    g.text_done()
    assert g.image_may_start() is True
    assert g.image_started() is True, "this request begins the phase: the caller releases the card first"
    assert g.phase and g.text_may_start() is False
    g.image_done()
    assert g.phase_may_end() is True
    g.phase_ended()
    assert g.text_may_start() is True
    g.text_started(waited=True)
    assert g.state()["text_waiting"] == 0 and g.state()["phases"] == 1 and g.state()["images"] == 1


def test_image_requests_join_a_standing_phase_without_a_second_release():
    g = IP.EntryGate(max_images_per_phase=4)
    g.image_asks()
    assert g.image_started() is True
    g.image_asks()
    assert g.image_may_start() is True and g.image_started() is False, "the second request joins: the card is already released"
    g.image_done()
    assert g.phase_may_end() is False, "one image request still runs"
    g.image_done()
    assert g.phase_may_end() is True
    assert g.counters["phases"] == 1 and g.counters["images"] == 2


def test_text_cannot_starve_behind_a_stream_of_image_requests():
    """DANGER DIRECTION: with a text request waiting, at most ``max_images`` image requests join the phase; the next one waits for the next phase,
    the phase ends although an image request waits."""
    g = IP.EntryGate(max_images_per_phase=2)
    g.image_asks()
    g.image_started()
    g.text_waits()
    g.image_asks()
    assert g.image_may_start() is True
    g.image_started()
    g.image_asks()
    assert g.image_may_start() is False, "the phase's share is used and text waits"
    g.image_held()
    assert g.counters["capped"] == 1
    g.image_done()
    g.image_done()
    assert g.phase_may_end() is True, "the phase ends with an image request still waiting"
    g.phase_ended()
    assert g.text_may_start() is False, "... which still holds NEW text requests back"
    assert g.image_may_start() is True, "and begins the next phase when no text runs"


def test_without_waiting_text_the_image_stream_is_not_capped():
    g = IP.EntryGate(max_images_per_phase=1)
    for _ in range(5):
        g.image_asks()
        assert g.image_may_start() is True
        g.image_started()
        g.image_done()
    assert g.counters["phases"] == 1 and g.counters["images"] == 5 and g.counters["capped"] == 0
    assert g.phase_may_end() is True


def test_the_phase_never_ends_under_a_running_image_and_never_without_a_phase():
    g = IP.EntryGate()
    assert g.phase_may_end() is False
    g.image_asks()
    g.image_started()
    g.text_waits()
    assert g.phase_may_end() is False
    g.image_done()
    assert g.phase_may_end() is True


def test_counters_never_go_negative():
    g = IP.EntryGate()
    g.text_done()
    g.image_done()
    g.text_started(waited=True)
    assert g.text_running == 1 and g.text_waiting == 0 and g.image_running == 0
