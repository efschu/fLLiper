# SPDX-License-Identifier: Apache-2.0
"""formhp-smallbook-1108: the small-pass price books the routed cold buffers a pass below the stream-all threshold REALLY allocates (measured
per width bucket), not the 2 x wave stream-all ring; a routed call above every measured one narrows its wave instead of an OOM; CHUNK-FIT names
the parts and whether the swap staging is in use. CPU only.

230v7n (log boot_weg2_dkrnfnvfp4bbar1sw311081047_2cfdde2189_1108_104739.D.log): 483 of 679 CHUNK-FIT passes at rows=64, avail ~490 MiB,
"small=458 MiB (demand 0.42 MiB/row x 1.25 + 256 + ring 168)"; the <= 64-token passes staged 6.8 cold experts per PASS on average (max 352 over
48 layers, 1072 passes; FORMHP-COLDISSUE experts=). The 256 is SMALL_FIXED_MIB; the swap staging (256) is booked separately (side-booked) and
stays booked: 47 swap jobs in those 10 min, stage held 2080 s / released 476 s, and not every cascade allocation honours the pass cap.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import pytest  # noqa: E402

MIB = 1 << 20
ELB = int(2.625 * MIB)          # one expert-layer: 168 MiB / (2 x 32)
GEO = 168 * MIB


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    saved = dict(CS.ROUTED_MEASURED)
    ver = CS.ROUTED_VER[0]
    over = dict(CS.ROUTED_OVER)
    CS.ROUTED_MEASURED.clear()
    CS.ROUTED_OVER.update({"n": 0, "max_over": 0})
    monkeypatch.delenv("FLLIPER_FORMHP_RING_ROUTED_MEASURED", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_HEAT_AHEAD", "0")      # (its group more: test_formhp_heat_ahead_1228)
    monkeypatch.setattr(cf, "ring_bytes_geometry", lambda rows: GEO)
    from flliper.srt import formhp_plan as P

    monkeypatch.setattr(P, "expert_layer_bytes", lambda: ELB)
    monkeypatch.setattr(CS, "mode_for_rows", lambda rows: "routed" if int(rows) < 6144 else "stream_all")
    yield
    CS.ROUTED_MEASURED.clear()
    CS.ROUTED_MEASURED.update(saved)
    CS.ROUTED_VER[0] = ver
    CS.ROUTED_OVER.update(over)


def _measure(T, rows_per_call, calls=CS.ROUTED_MIN_CALLS):
    for i in range(calls):
        CS._routed_note(T, rows_per_call if i % 7 == 0 else max(0, rows_per_call - 3))


def test_routed_pass_books_the_measured_buffers_not_the_ring():
    _measure(64, 6)                                     # the 64-token passes: at most 6 cold rows in one layer call
    b, src = cf.ring_parts(64)
    # R = ceil(6 x 1.25) = 8 -> one buffer of 8 slots = 21 MiB (was the 2 x 32 slot ring = 168 MiB)
    assert b == 8 * ELB and src.startswith("routed-measured 8 rows = ceil(p99 6 of last 480/480 calls")
    assert cf.ring_bytes(64) == 8 * ELB
    old = int((cf.SMALL_SLACK * 0.42 * 64 + cf.SMALL_FIXED_MIB) * MIB) + GEO
    new = cf.small_need_bytes(64, 0.42)
    assert new == old - GEO + 8 * ELB and new < 320 * MIB  # 458 -> 311 MiB for a 64-row pass


def test_unmeasured_width_and_stream_all_keep_the_geometry():
    _measure(64, 6, calls=CS.ROUTED_MIN_CALLS - 1)
    assert cf.ring_parts(64) == (GEO, "routed-unmeasured")
    _measure(8192, 6)
    assert cf.ring_parts(8192) == (GEO, "geometry")     # stream-all: the whole ring is allocated
    _measure(512, 40)                                   # a width whose calls exceed one wave: 2 x 32 slots = the geometry
    assert cf.ring_parts(512)[0] == GEO


def test_b1_unmeasured_bucket_inherits_from_the_measured_lower_one():
    """Review eab5ff6e0 B1 (self-lock): only the 64-row bucket runs and is measured; a wider width must not fall back to the geometry (it would never
    fit, never run, never be measured) -- it inherits the lower bucket's p99 scaled linearly with T, capped at the geometry."""
    _measure(64, 2)
    b, src = cf.ring_parts(190)
    assert b == 8 * ELB and "inherited p99 2 at <= 64 rows x 190/64" in src   # 2 x 190/64 = 5.9 x 1.25 -> 8 slots
    assert cf.ring_parts(384)[0] == 15 * ELB                                   # 2 x 6 = 12 x 1.25 = 15 slots
    assert cf.ring_parts(2048)[0] == GEO                                       # 64 x 1.25 > wave: 2 x 32 = the geometry (cap)
    _measure(256, 1)                                                           # its own measurement wins once it ran
    assert cf.ring_parts(190)[0] == 2 * ELB


def test_b2_a_storm_ages_out_of_the_window():
    """Review eab5ff6e0 B2: the booking is the p99 of the last 480 calls, not the boot maximum for every wider bucket."""
    _measure(64, 6)
    CS._routed_note(64, 40)                              # one storm call: not the p99 of 480
    assert cf.ring_parts(64)[0] == 8 * ELB
    for _ in range(10):
        CS._routed_note(64, 40)                          # a storm pass: the p99 follows ...
    _measure(64, 6, calls=CS.ROUTED_RECALC)
    assert cf.ring_parts(64)[0] == GEO
    _measure(64, 6, calls=CS.ROUTED_WINDOW)              # ... and leaves with it
    assert cf.ring_parts(64)[0] == 8 * ELB


def test_m1_overrun_above_the_booking_is_counted_and_named(caplog):
    _measure(64, 2)                                      # booked ceil(2 x 1.25) = 3 rows
    with caplog.at_level("WARNING"):
        CS._routed_note(64, 10)
    assert CS.ROUTED_OVER["n"] == 1 and CS.ROUTED_OVER["max_over"] == 7
    assert any("ROUTED OVER-BOOK" in r.getMessage() for r in caplog.records)


def test_wider_passes_run_without_a_lend_when_the_measured_need_fits(monkeypatch):
    """65-384-row passes come about without a lend: with the geometry ring the small price (0.525 MiB/row + 256 + 168) never fits 400 MiB and
    every pass runs at the 64-row page (230v7n); priced at the measured routed rows the fit picks a wider width."""
    monkeypatch.setattr(cf, "plan_line_mib", lambda: 0)
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: 0)
    monkeypatch.setattr(cf, "_pool_credit", lambda rows: 0)
    monkeypatch.setattr(cf, "_pool_need", lambda rows: 0)
    monkeypatch.setattr(cf, "small_measured_bytes", lambda rows: None)
    plan = lambda r: 50 << 30  # noqa: E731 -- the measured/plan price never decides here
    avail = 400 * MIB
    monkeypatch.setenv("FLLIPER_FORMHP_RING_ROUTED_MEASURED", "0")
    assert cf.fit_rows(4096, avail, 64, None, plan, 0.42) == 64             # geometry: 64-row passes only
    monkeypatch.delenv("FLLIPER_FORMHP_RING_ROUTED_MEASURED")
    _measure(64, 2)                                                         # only the 64-row passes ever ran
    w = cf.fit_rows(4096, avail, 64, None, plan, 0.42)
    assert 64 < w <= 384 and w == 192                                       # 192: 100.8 + 256 + 21 MiB <= 400; 256: 416 > 400
    _measure(256, 1)                                                        # the 192-row passes measured themselves
    _measure(512, 2)
    assert cf.fit_rows(4096, 480 * MIB, 64, None, plan, 0.42) == 384        # 384: 201.6 + 256 + 8 MiB (p99 2 -> 3 slots) <= 480; 448: 499 > 480


def test_switch_off_is_the_geometry(monkeypatch):
    _measure(64, 6)
    monkeypatch.setenv("FLLIPER_FORMHP_RING_ROUTED_MEASURED", "0")
    assert cf.ring_parts(64) == (GEO, "geometry")


def test_memo_key_moves_with_the_measurement():
    a = cf._ring_sig()
    _measure(64, 6)
    assert cf._ring_sig() != a


def test_routed_call_above_the_booking_narrows_its_wave_instead_of_oom(monkeypatch):
    calls = {"n": 0}
    real_empty = torch.empty

    def empty(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise torch.OutOfMemoryError("CUDA out of memory (test)")
        return real_empty(*a, **k)

    monkeypatch.setattr(CS.torch, "empty", empty)
    monkeypatch.setattr(CS, "_slot_buf", lambda role, n, shape, dev: real_empty((n, *shape), dtype=torch.uint8))
    ns = types.SimpleNamespace(device="cpu", stats={})
    bufs, W, nbuf = CS.GpuStreamColdWave._routed_bufs(ns, 40, 64, 32, (4,), (2,))
    assert W == 8 and nbuf == 2 and len(bufs) == 2 and bufs[0][0].shape[0] == 8
    assert ns.stats["routed_oom"] == 1
    calls["n"] = 1                                       # no OOM: the measured wave as asked
    bufs, W, nbuf = CS.GpuStreamColdWave._routed_bufs(ns, 6, 64, 6, (4,), (2,))
    assert (W, nbuf) == (6, 1)


def test_routed_note_records_per_width_bucket():
    CS._routed_note(64, 5)
    CS._routed_note(60, 9)
    CS._routed_note(65, 2)
    m6, m7 = CS.ROUTED_MEASURED[6], CS.ROUTED_MEASURED[7]
    assert (m6[0], list(m6[1]), m6[2]) == (2, [5, 9], None) and (m7[0], list(m7[1])) == (1, [2])   # p99 only from ROUTED_MIN_CALLS on
    assert CS.routed_booked_rows(64) is None


def test_stage_note_names_whether_the_staging_is_in_use(monkeypatch):
    fake = types.SimpleNamespace(_INSTALLED=object(), staging_pending=lambda: ("job", 0.0))
    monkeypatch.setitem(sys.modules, "flliper.srt.layers.moe.formhp_swap_cascade", fake)
    assert cf.stage_use_note() == "in use: job"
    fake.staging_pending = lambda: ("planning", 0.0)
    assert cf.stage_use_note() == "pending: planning"
    fake.staging_pending = lambda: ("", 0.0)
    monkeypatch.setattr(cf, "stage_demand", lambda now=None: "hold 4/120 s")
    assert cf.stage_use_note() == "idle, booked: hold 4/120 s"
    monkeypatch.setattr(cf, "stage_demand", lambda now=None: "")
    assert cf.stage_use_note() == "idle, booked: no hold"
    monkeypatch.delitem(sys.modules, "flliper.srt.layers.moe.formhp_swap_cascade")
    assert cf.stage_use_note() == "no driver"


def test_chunk_fit_line_names_the_parts():
    src = open(cf.__file__).read()
    assert "not the swap staging; ring src=" in src and "[{stage_use_note()}]" in src
