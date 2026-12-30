"""nemochonk-1221 (k46h) -- the flip's commit on the decode round's REPLAY tick without a host wait.

Device 639a635316 (21.12., sitze8 load): py-spy 11 of 108 scheduler samples in formhp_control.apply_cells (the pageable ``.to(dev)``,
a wait for the whole stream) and 3 in the flip's allocator readings (memory_stats_as_nested_dict); DSTEP v_tick 9.71 ms a bs8 round (operation
0.1-1.15); FORMHP-SWAP-SEC 11.7 ms a flip job, max 229 ms. S2 (5467850192) made the SAFE-POINT edit non-blocking and left the replay tick blocking.

The fixtures are test_formhp_relocev_s2_1109's (a fake CUDA that records the calls, a lean flip driver)."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_relocev_s2_1109 import _flip_driver, fake_cuda, fl  # noqa: E402,F401 -- fake_cuda is a fixture

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _replay_driver(rec, lanes):
    d = _flip_driver(rec, lanes)
    d._replay_tick = True                                               # the decode round's tick (tick_deferred inside before_replay)
    d.job.bufswap = True
    return d


def test_the_replay_tick_edit_is_nonblocking_without_host_lanes(fake_cuda):
    """No host lanes (pdconc side off, the operation's form): every reader of the live map runs on the stream the verify graph replays on -- the edit
    goes non-blocking, the commit event is recorded behind it, no stream sync. MUTANT (S2's exception, ``and not _replay_tick``): the blocking edit."""
    rec = fake_cuda
    fl.clear()
    d = _replay_driver(rec, False)
    d._flip_local_and_send(d.job)
    assert rec.calls[0] == "apply_cells:nb", rec.calls
    assert "stream.synchronize" not in rec.calls and any(c.endswith(".record") for c in rec.calls)
    assert rec.calls.index("apply_cells:nb") < next(i for i, c in enumerate(rec.calls) if c.endswith(".record"))
    assert "digest:host" in rec.calls                                   # the host copy is digested, no device read
    assert d.commit_ev_stats.get("edit_nb") == 1 and not d.commit_ev_stats.get("edit_block")


def test_switch_zero_keeps_the_blocking_replay_edit(fake_cuda, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_REPLAY_EDIT_NONBLOCKING", "0")
    fl.clear()
    d = _replay_driver(fake_cuda, False)
    d._flip_local_and_send(d.job)
    assert fake_cuda.calls[0] == "apply_cells", fake_cuda.calls
    assert d.commit_ev_stats.get("edit_block") == 1


def test_with_host_lanes_only_the_control_event_order_allows_it(fake_cuda):
    """Host lanes (lane P on its own stream): non-blocking only with S2's order (the record's after_send records the control event every lane waits
    for); lanes without that order keep the blocking edit."""
    rec = fake_cuda
    fl.install_host(object())
    try:
        d = _replay_driver(rec, True)
        d._s2 = True
        d._flip_local_and_send(d.job)
        assert rec.calls[0] == "apply_cells:nb", rec.calls
        rec.calls.clear()
        d2 = _replay_driver(rec, False)                                 # lanes, but the control record has no after_send: no device order
        d2._s2 = True
        d2._flip_local_and_send(d2.job)
        assert rec.calls[0] == "apply_cells", rec.calls
    finally:
        fl.clear()


def test_a_bufswap_flip_takes_no_allocator_reading(fake_cuda, monkeypatch):
    """A buffer-swap flip writes no slot byte: no note_foreign_begin (and no note_foreign_work after it). MUTANT (the reading for every flip): a
    cascade job (bytes landed in its commit) keeps both."""
    from flliper.srt.model_executor import vram_peak_window as vpw

    seen = []
    monkeypatch.setattr(vpw, "note_foreign_begin", lambda: seen.append("begin"))
    fl.clear()
    d = _replay_driver(fake_cuda, False)
    d._flip_local_and_send(d.job)
    assert seen == []
    d2 = _replay_driver(fake_cuda, False)
    d2.job.bufswap = False
    d2._flip_local_and_send(d2.job)
    assert seen == ["begin"]
    assert sc.CascadeSwapDriver._flip_carries_no_bytes(d.job) and not sc.CascadeSwapDriver._flip_carries_no_bytes(d2.job)


def test_the_flip_steps_are_timed_into_the_summary(fake_cuda):
    fl.clear()
    d = _replay_driver(fake_cuda, False)
    d._flip_local_and_send(d.job)
    d._flip_local_and_send(d.job)
    cs = d.commit_ev_stats
    assert cs["edit_n"] == 2 and cs["digest_n"] == 2 and cs["send_n"] == 2
    assert cs["edit_ms_max"] >= 0.0 and cs["edit_ms"] >= cs["edit_ms_max"]
    line = d._commit_ev_fmt()
    assert "flip_steps edit=" in line and "edit_nb=2" in line and "edit_block=0:" in line and "foreign_skipped=" in line


def test_the_replay_edit_rule_reads_the_lanes_and_the_switch(monkeypatch):
    d = type("D", (), {})()
    d._s2 = False
    d.control = None
    fl.clear()
    assert sc.CascadeSwapDriver._replay_edit_nb_ok(d) is True            # no lanes: stream order alone
    fl.install_host(object())
    try:
        assert sc.CascadeSwapDriver._replay_edit_nb_ok(d) is False       # lanes without the control order
    finally:
        fl.clear()
    monkeypatch.setenv("FLLIPER_FORMHP_REPLAY_EDIT_NONBLOCKING", "0")
    assert sc.CascadeSwapDriver._replay_edit_nb_ok(d) is False
    _ = np  # numpy kept for the fixtures' arrays
