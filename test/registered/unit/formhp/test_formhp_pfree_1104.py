# SPDX-License-Identifier: Apache-2.0
"""formhp-pfree-1104: pending-free and fragmentation of the prefill pass -- the inventory of the record_stream sites and the measurement that
decides the fix.

230bj (``boot_weg2_dkrnfnvfp4bbar1sw311040758_471ffa260e_1104_075820.D.log``), 130 fresh pool passes >= 2000 rows (FORMHP-PFPOOL PASS): pool 0.765
MiB/row = allocated peak 0.400 + pending (active - allocated) 0.252 + split 0.113. A ring of fixed buffers holds a buffer exactly as long as
record_stream does (until the consuming stream passes it): it shrinks the SPLIT, not the PENDING; only a shorter lifetime (a bounded host lead)
shrinks the pending. FORMHP-PF-LAYERMEM now reads pending / split / reserved at every window entry of every 4th pass and names which one it is.

The inventory test pins every record_stream site of the Form B path (16; 15 since formhp-pendfree-1104) with the stream that reads the buffer: a change that drops one without
its replacement (an event chain or a ring release) turns it red.

CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_pf_layermem as lm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
SRT = Path(lm.__file__).resolve().parent

# (file under flliper/srt, the protecting statement, the stream that reads the buffer after the producer freed it, on the 5090's prefill pass?)
SITES = [
    # formhp-pendfree-1104: the window's payload and range A's early copy share ONE site (_hold_put_payload), reached only with
    # FLLIPER_FORMHP_PENDFREE=0 or under a capture; else formhp_pendfree releases them in stream order (test_formhp_pendfree_1104)
    ("formhp_worker_forward.py", "t.record_stream(st)", "put stream per peer (window h_wire / ids32 / w32 + range A's early copy; PENDFREE off)", True),
    # formhp-rsrest-1109: the pulled partial and the host-staged inbox partial are held in formhp_pendfree and released after the add that reads them; the two
    # helpers fall back to record_stream where no pool route stands (PENDFREE off, a capture, an eager round)
    ("layers/moe/formhp_exchange.py", "t.record_stream(s)", "the streams a collect's buffers are read on (_dc_hold; PENDFREE off)", True),
    ("layers/moe/formhp_exchange.py", "t.record_stream(stream)", "compute stream (pulled partial / host-staged inbox partial; no route of the pass pool)", True),
    ("layers/moe/formhp_pfhyb.py", "t.record_stream(side)", "pfhyb side stream (D2H of the dropped rows' slots / weights / h_wire)", True),
    ("layers/moe/formhp_pfhyb.py", "p_dev.record_stream(cur)", "compute stream (CPU part uploaded on the side stream)", True),
    ("layers/moe/formhp_pfhyb.py", "i_dev.record_stream(cur)", "compute stream (its row index)", True),
    ("layers/moe/formhp_transport.py", "flat.record_stream(self.stream)", "host-staged transport stream (async put; the tensor is kept in _inflight too)", True),
    ("layers/moe/formhp_peer_cold.py", "t.record_stream(cs)", "peer copy stream (a staging buffer replaced by a larger one, nemochonk-422b r6c)", False),
    ("layers/moe/formhp_peer_cold.py", "w13b.record_stream(cs._copy_stream)", "peer copy stream (3080 process: cold ring buffers)", False),
    ("layers/moe/formhp_peer_cold.py", "w2b.record_stream(cs._copy_stream)", "peer copy stream (3080 process)", False),
    ("layers/moe/formhp_peer_cold.py", "pend[3].record_stream(self._stream._copy_stream)", "peer copy stream (stale prefetch dropped)", False),
    ("layers/moe/formhp_peer_cold.py", "pend[4].record_stream(self._stream._copy_stream)", "peer copy stream (stale prefetch dropped)", False),
    ("layers/moe/formhp_marlin_grouped.py", "a.record_stream(cur)", "compute stream (capture selftest harness only)", False),
    ("formhp_graph_window.py", "shared_out.record_stream(cur)", "compute stream (shared expert on the side stream, decode window)", False),
    ("formhp_pdconc.py", "b.record_stream(cur)", "forward stream (green event selftest)", False),
    ("formhp_pdconc.py", "x.record_stream(s)", "forward / copy stream (thread B's outputs, side read)", False),
]


@pytest.mark.parametrize("path,stmt,reader,prefill", SITES, ids=[f"{p}:{s.strip()[:28]}" for p, s, _r, _f in SITES])
def test_every_record_stream_site_is_inventoried_and_protected(path, stmt, reader, prefill):
    src = (SRT / path).read_text()
    assert stmt in src, f"{path}: '{stmt.strip()}' (read by: {reader}) -- removed without its replacement? update the pfree inventory"


def test_the_inventory_is_complete():
    """No record_stream call of the Form B files outside the inventory (a new one must be listed with its reader)."""
    files = sorted({p for p, _s, _r, _f in SITES})
    counted = 0
    for p in files:
        for ln in (SRT / p).read_text().splitlines():
            code = ln.split("#", 1)[0]
            if ".record_stream(" in code and "def " not in code:
                counted += 1
    assert counted == len(SITES), (counted, len(SITES))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# FORMHP-PF-LAYERMEM: pending / split per window entry decide host lead vs per-layer side buffers vs fragmentation
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Cuda:
    def __init__(self):
        self.a = 27000 * MIB
        self.peak = self.a
        self.pend = 0
        self.split = 0
        self.res = 34000 * MIB

    def memory_allocated(self):
        return self.a

    def max_memory_allocated(self):
        return self.peak

    def memory_stats(self):
        return {"active_bytes.all.current": self.a + self.pend, "allocated_bytes.all.current": self.a,
                "inactive_split_bytes.all.current": self.split, "reserved_bytes.all.current": self.res}


def _sampled_pass(cu, rows, pend_step, split, layers=48):
    lm.reset_for_tests()
    import os as _os

    _os.environ["FLLIPER_FORMHP_PF_LAYERMEM_STATS_EVERY"] = "1"
    try:
        cu.split = split * MIB
        for layer in range(layers):
            cu.pend = int(pend_step * layer * MIB)
            lm.note_layer(cu, 1, layer, rows, now=0.0)
        return lm.note_layer(cu, 2, 0, rows, now=100.0)
    finally:
        _os.environ.pop("FLLIPER_FORMHP_PF_LAYERMEM_STATS_EVERY", None)


def test_a_pending_that_grows_with_the_layers_is_host_lead():
    text = _sampled_pass(_Cuda(), 6144, 30.0, 100)          # 30 MiB more pending at every layer: 1410 MiB at the last
    assert "pending_kind=host_lead" in text and "pending_max=1410 MiB" in text, text


def test_a_flat_pending_is_a_per_layer_side_buffer():
    cu = _Cuda()
    lm.reset_for_tests()
    os.environ["FLLIPER_FORMHP_PF_LAYERMEM_STATS_EVERY"] = "1"
    try:
        for layer in range(48):
            cu.pend = 600 * MIB
            lm.note_layer(cu, 1, layer, 6144, now=0.0)
        text = lm.note_layer(cu, 2, 0, 6144, now=100.0)
    finally:
        os.environ.pop("FLLIPER_FORMHP_PF_LAYERMEM_STATS_EVERY", None)
    assert "pending_kind=per_layer_side" in text, text


def test_a_split_above_the_pending_is_fragmentation():
    text = _sampled_pass(_Cuda(), 6144, 0.0, 900)
    assert "pending_kind=fragmentation" in text and "inactive_split_max=900 MiB" in text, text


def test_only_every_nth_pass_reads_the_stats():
    lm.reset_for_tests()
    cu = _Cuda()
    calls = {"n": 0}
    real = cu.memory_stats

    def counted():
        calls["n"] += 1
        return real()

    cu.memory_stats = counted
    for rnd in range(1, 9):
        for layer in range(4):
            lm.note_layer(cu, rnd, layer, 6144, now=float(rnd) * 100.0)
    assert calls["n"] == 2 * 4  # passes 4 and 8 of 8 (default every 4th), 4 window entries each


def test_unreadable_stats_never_raise_and_switch_off():
    lm.reset_for_tests()

    class Bad(_Cuda):
        def memory_stats(self):
            raise RuntimeError("x")

    os.environ["FLLIPER_FORMHP_PF_LAYERMEM_STATS_EVERY"] = "1"
    try:
        cu = Bad()
        for layer in range(4):
            lm.note_layer(cu, 1, layer, 6144, now=0.0)
        text = lm.note_layer(cu, 2, 0, 6144, now=100.0)
        assert text is not None and "pending_kind" not in text
        os.environ["FLLIPER_FORMHP_PF_LAYERMEM_STATS_EVERY"] = "0"
        assert lm.stats_every() == 0
    finally:
        os.environ.pop("FLLIPER_FORMHP_PF_LAYERMEM_STATS_EVERY", None)


def test_the_ple_layer_is_one_layer_not_48():
    """The hypothesis '48 x 2560 x 2 B held across the layers' is refuted by the checkpoint: ple_layer_ids = [2] (one PLE layer); its peak is the
    short conv's three [rows, 4 x 2560] bf16 copies inside that layer (formhp_plan.ple_short_conv_transient_mib: 61472 B/row)."""
    from flliper.srt import formhp_plan as P

    assert P.ple_short_conv_transient_mib(16384) == pytest.approx(16384 * 61472 / MIB, rel=0.02)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# ROOM-RAM-COPY: 0.41-0.58 GB/s = 6.7-7.7 ms per expert (crc32 of a record ~0.5 ms here): serial preadv at queue depth 1 -> readahead advice
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Geom:
    rec = 4096
    gu_bytes = 1024
    down_off = 2048
    down_bytes = 1024


class _Store:
    geom = _Geom()

    def __init__(self, path):
        import numpy as np

        self.path = path
        self._ix = np.zeros((8, 5), dtype=np.int64)
        self._ix[[1, 3, 5], 0] = 1  # experts 1, 3, 5 are in the store

    def index(self, layer):
        return self._ix

    def bin_path(self, layer):
        return str(self.path)


def test_the_room_copy_asks_for_every_record_of_a_job_at_once(tmp_path, monkeypatch):
    from flliper.srt import formhp_room_copy as rcm

    f = tmp_path / "layer.bin"
    f.write_bytes(b"\0" * 8 * 4096)
    seen = []
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, off, n, adv: seen.append((off, n, adv)), raising=False)
    rs = rcm.RowSource(_Store(f), None)
    n = rs.prefetch([(0, 1, 10), (0, 3, 11), (0, 4, 12), (0, 5, 13)])  # expert 4 is not in the store: no advice
    assert n == 3 and [o for o, _n, _a in seen] == [4096, 3 * 4096, 5 * 4096] and all(a == os.POSIX_FADV_WILLNEED for _o, _n, a in seen)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_RAM_COPY_READAHEAD", "0")
    assert rs.prefetch([(0, 1, 10)]) == 0


def test_the_worker_advises_before_its_first_read():
    import inspect

    from flliper.srt import formhp_room_copy as rcm

    # formhp-rc2-1104: the job's coordinator (``_run``) advises ONCE, before the first lane starts reading (lane 0 runs inline after it,
    # the helper lanes start after it); the behaviour is pinned in test_formhp_rc_1104 (called once per job, not per lane)
    src = inspect.getsource(rcm.RoomRamCopy._run)
    i = src.index('pre(job["items"])')
    assert i < src.index("_lane_start(", i) and i < src.index("self._lane(job, lanes[0]", i)


def test_the_line_names_the_price_of_the_stats_reads(monkeypatch):
    """Review SOLL (v3): the memory_stats reads cost scheduler-thread time -- the sampled line names it (stats_us, reads, us each)."""
    clock = iter(range(0, 10**9, 2500))  # 2.5 us per perf_counter_ns step: every read costs 2500 ns
    monkeypatch.setattr(lm, "_now_ns", lambda: next(clock))
    text = _sampled_pass(_Cuda(), 6144, 30.0, 100, layers=8)
    assert "stats_us=20 (8 reads, 2.5 us each" in text, text


# formhp-statsus-1104 -- 230bq (boot_..._3b28d66798_1104_163041.D.log): "stats_us=5088 (48 reads, 106.0 us each)", up to 45175 us per
# sampled pass on the scheduler thread. A sampled pass reads memory_stats at the first / middle / last window entry only.
def _sampled_pass_layers(cu, rows, pend_step, layers=48, n_layers=48):
    lm.reset_for_tests()
    os.environ["FLLIPER_FORMHP_PF_LAYERMEM_STATS_EVERY"] = "1"
    calls = {"n": 0}
    real = cu.memory_stats

    def counted():
        calls["n"] += 1
        return real()

    cu.memory_stats = counted
    try:
        for layer in range(n_layers):
            cu.pend = int(pend_step * layer * MIB)
            lm.note_layer(cu, 1, layer, rows, now=0.0, layers=layers)
        n = calls["n"]
        return lm.note_layer(cu, 2, 0, rows, now=100.0, layers=layers), n
    finally:
        os.environ.pop("FLLIPER_FORMHP_PF_LAYERMEM_STATS_EVERY", None)


def test_statsus_a_sampled_pass_reads_three_points_not_48(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_LAYERMEM_STATS_FULL_EVERY", "0")   # v2: no full profile in this pass
    clock = iter(range(0, 10**9, 106_000))  # 106 us per read, the live price
    monkeypatch.setattr(lm, "_now_ns", lambda: next(clock))
    text, n = _sampled_pass_layers(_Cuda(), 11226, 30.0)
    assert n == 3, n
    assert "(3 reads, 106.0 us each" in text and "stats_us=318" in text, text   # 318 us, was 5088 us for 48 reads
    assert "profile=3pt" in text, text


def test_statsus_the_pending_statement_survives_three_points():
    """v2: the first sampled pass of a boot is a FULL profile -- it carries the verdict; a 3pt pass names its maxima lower bounds, no kind."""
    text, _n = _sampled_pass_layers(_Cuda(), 6144, 30.0)          # 30 MiB more pending per layer: 1410 MiB at the last (layer 47)
    assert "profile=full" in text and "pending_kind=host_lead" in text and "pending_max=1410 MiB" in text and "pending_first=0" in text, text
    text, _n = _sampled_pass_layers(_Cuda(), 6144, 0.0)
    assert "pending_kind=fragmentation" in text or "pending_kind=per_layer_side" in text, text
    os.environ["FLLIPER_FORMHP_PF_LAYERMEM_STATS_FULL_EVERY"] = "0"
    try:
        text, _n = _sampled_pass_layers(_Cuda(), 6144, 30.0)
    finally:
        os.environ.pop("FLLIPER_FORMHP_PF_LAYERMEM_STATS_FULL_EVERY", None)
    assert "profile=3pt" in text and "pending_kind=lower-bound" in text and "host_lead" not in text, text


# formhp-statsus-v2-1104 -- review harmfloor-review-1104 (stats_us FIX): with 3 points the maxima are lower bounds and the verdict can flip
def _profile_passes(profile, n_passes, layers=None):
    """``n_passes`` sampled passes (STATS_EVERY=1) of the same per-layer (pending, split) profile; the lines and the stats reads per pass."""
    lm.reset_for_tests()
    os.environ["FLLIPER_FORMHP_PF_LAYERMEM_STATS_EVERY"] = "1"
    L = len(profile) if layers is None else layers
    out = []
    try:
        cu = _Cuda()
        calls = {"n": 0}
        real = cu.memory_stats

        def counted():
            calls["n"] += 1
            return real()

        cu.memory_stats = counted
        for p in range(n_passes):
            n0 = calls["n"]
            for layer, (pend, split) in enumerate(profile):
                cu.pend, cu.split = int(pend * MIB), int(split * MIB)
                lm.note_layer(cu, 1 + p, layer, 6144, now=0.0, layers=L)
            out.append(calls["n"] - n0)
        last = lm.note_layer(cu, 1 + n_passes, 0, 6144, now=1000.0, layers=L)
        return out, last
    finally:
        os.environ.pop("FLLIPER_FORMHP_PF_LAYERMEM_STATS_EVERY", None)


_S1 = [(min(1000.0, 1000.0 * l / 30) if l <= 30 else 1000.0 - 600.0 * (l - 30) / 17, 50.0) for l in range(48)]   # reviewer s1
_S2 = [(200.0, 900.0 if 10 <= l <= 14 else 50.0) for l in range(48)]                                               # reviewer s2


def test_statsus_v2_every_8th_sampled_pass_reads_the_full_profile():
    reads, _last = _profile_passes(_S1, 17)
    assert reads == [48, 3, 3, 3, 3, 3, 3, 3, 48, 3, 3, 3, 3, 3, 3, 3, 48], reads


def test_statsus_v2_s1_full_profile_keeps_per_layer_side_and_3pt_names_no_kind(caplog):
    import logging

    with caplog.at_level(logging.INFO, logger=lm.__name__):
        _profile_passes(_S1, 2)
    lines = [r.getMessage() for r in caplog.records if lm.MARK in r.getMessage()]
    assert len(lines) == 2, lines
    assert "profile=full" in lines[0] and "pending_kind=per_layer_side" in lines[0] and "pending_max=1000 MiB" in lines[0], lines[0]
    assert "profile=3pt" in lines[1] and "pending_kind=lower-bound" in lines[1] and "host_lead" not in lines[1], lines[1]


def test_statsus_v2_s2_split_peak_between_points_full_says_fragmentation(caplog):
    import logging

    with caplog.at_level(logging.INFO, logger=lm.__name__):
        _profile_passes(_S2, 2)
    lines = [r.getMessage() for r in caplog.records if lm.MARK in r.getMessage()]
    assert "profile=full" in lines[0] and "pending_kind=fragmentation" in lines[0], lines[0]
    assert "profile=3pt" in lines[1] and "per_layer_side" not in lines[1] and "pending_kind=lower-bound" in lines[1], lines[1]


def test_statsus_v2_wavefront_ranges_are_named():
    """review (nachrangig): the wavefront form repeats the layer index per range -- 2 x 48 entries of a 48-layer round."""
    ss = lm.stats_summary(6144, [{"active": 10 * MIB, "alloc": 0, "split": 0, "reserved": 0}] * 96)
    ss.update(full=1.0, entries=96.0, layers=48.0)
    text = lm.stats_text(ss)
    assert "ranges=2.0" in text and "profile=full" in text, text
    ss.update(entries=48.0)
    assert "ranges=" not in lm.stats_text(ss)


def test_statsus_unknown_layer_count_reads_every_entry():
    _text, n = _sampled_pass_layers(_Cuda(), 6144, 30.0, layers=0)
    assert n == 48


def test_statsus_switch_zero_reads_every_entry(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_LAYERMEM_STATS_POINTS", "0")
    _text, n = _sampled_pass_layers(_Cuda(), 6144, 30.0)
    assert n == 48


def test_statsus_the_worker_passes_the_layer_count():
    import inspect

    from flliper.srt import formhp_worker_forward as wf

    assert "layers=int(L)" in inspect.getsource(wf)
