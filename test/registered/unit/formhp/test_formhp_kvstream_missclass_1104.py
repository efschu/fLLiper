# SPDX-License-Identifier: MIT AND Apache-2.0
"""formhp-d2b1-1104 (plan v8 D2b-1, the H5a counter): the FORMHP-KVSTREAM miss split NEW vs EVICTED, on CPU through the host simulation of the
unmodified CUDA kernels. What is pinned:
  * first touches count as NEW (never stamped), and misses_new + misses_evicted == misses exactly (both count a PLACED miss);
  * a block the clock sweep pushed out of the ring counts as EVICTED when it is wanted again within the window k ("war vor <= k Calls resident");
  * outside the window the same re-miss counts as NEW again;
  * a whole eviction step stamps exactly `need` blocks (one victim per miss) and the stamp array is the classification's whole history;
  * COHERENCE leaves count as NEW (review G1/G2): a whole-map drop stamps only the blocks that were resident (and as -1), a foreign invalidation
    stamps -1 -- neither is space pressure a bigger ring would take;
  * the switch off (FLLIPER_FORMHP_KV_STREAM_MISS=0) leaves the plain counters and the new fields at 0;
  * counters_line carries the fields and the rounds stash; the rounds-gated monitor prints every N rounds and holds between them; the poll itself
    only reads (review G5) -- rates, the line and the FEATURE-EFFECT feed are built once, when the line prints;
  * (formhp-d2b1b) the FEATURE-EFFECT record kvstream-miss: the verdict is the FINDING on the WINDOW between two lines (review H1: boot sums would
    make it a boot mean) -- RING at evicted-share p50 >= half, OVERLAP below, NO_EFFECT until a window with misses exists; the components
    misses/call, avg_set, resolve_us, copy_us ride along.
The ~us fields are %globaltimer windows (ns on device AND in the sim, review G3), asserted only for presence -- their values are hardware-side.

Compile once under /tmp/q1_pytest_long.lock before running this file (the sim library is cached by source hash); the tests then run under the short lock.
CPU only (CUDA_VISIBLE_DEVICES=, TRITON_INTERPRET=1)."""

from __future__ import annotations

import logging
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["TRITON_INTERPRET"] = "1"

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

RB = 512  # one K (or V) cell: 2 heads x 256 fp8
POOL_ROWS = 8192  # 2048 blocks over 1024 slots: the second whole fill must evict
SLOTS = 1024


@pytest.fixture(scope="module")
def ks():
    from flliper.srt import formhp_kvstream as m

    return m


def make_layer(ks):
    import torch

    hk = torch.randint(0, 256, (POOL_ROWS, RB), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    hv = torch.randint(0, 256, (POOL_ROWS, RB), dtype=torch.uint8, generator=torch.Generator().manual_seed(2))
    ak = torch.zeros(SLOTS * 4, RB, dtype=torch.uint8)
    av = torch.zeros(SLOTS * 4, RB, dtype=torch.uint8)
    return ks.LayerStream(hk, hv, ak, av, SLOTS)


def sel(blocks):
    import torch

    cells = [b * 4 + c for b in blocks for c in range(4)]
    row = torch.full((1, len(cells)), -1, dtype=torch.int32)
    row[0, :] = torch.tensor(cells, dtype=torch.int32)
    return row


def stamps(layer):
    return layer.block_stamp.cpu().tolist()


# ------------------------------------------------------------------------------------------------------------------ the split itself
def test_first_touches_are_new_and_the_split_equals_misses(ks):
    layer = make_layer(ks)
    layer.resolve(sel(range(1024)))  # epoch 1: the whole ring from empty
    c = layer.counters()
    assert c["misses"] == 1024 and c["misses_new"] == 1024 and c["misses_evicted"] == 0, c
    assert c["overflow"] == 0 and c["bad_ids"] == 0
    layer.resolve(sel(range(1024)))  # epoch 2: every block hits
    c = layer.counters()
    assert c["misses"] == c["misses_new"] + c["misses_evicted"] == 1024, c  # no new miss, the split still sums to misses exactly
    assert c["copy_ns"] >= 0 and c["resolve_ns"] > 0 and c["wset_sum"] >= c["misses"]  # %globaltimer windows (G3): ns on device AND in the sim


def test_capacity_push_then_rewanted_inside_the_window_is_evicted(ks):
    layer = make_layer(ks)
    layer.resolve(sel(range(1024)))       # epoch 1: blocks 0..1023 fill the ring
    layer.resolve(sel(range(1024, 1536)))  # epoch 2: 512 fresh misses, each takes one victim -> exactly 512 stamps of epoch 2
    c = layer.counters()
    assert c["misses"] == 1536 and c["misses_new"] == 1536 and c["misses_evicted"] == 0, c
    st = stamps(layer)
    evicted = [b for b in range(2048) if st[b] == 2]
    assert len(evicted) == 512, len(evicted)
    assert all(st[b] != -1 for b in evicted) and all(b < 1024 for b in evicted)  # victims come from the first fill
    layer.resolve(sel(evicted[:100]))     # epoch 3: age 1 <= k (default 8) -> EVICTED
    c = layer.counters()
    assert c["misses_evicted"] == 100, c
    assert c["misses_new"] == 1536 and c["misses"] == c["misses_new"] + c["misses_evicted"], c
    # the classification is a READ of the stamp array and two counters -- a placed block keeps its map state exactly as the clean path leaves it:
    # resident again, reference bit set (a branch that clobbered slot_ref beside the count would age the block out of the ring early -- mutant DM6)
    pt, sb, sr = layer.page_table.cpu().tolist(), layer.slot_block.cpu().tolist(), layer.slot_ref.cpu().tolist()
    assert all(pt[b] >= 0 and sr[pt[b]] == 1 and sb[pt[b]] == b for b in evicted[:100]), "placed blocks: map entry + reference bit intact"


def test_outside_the_window_the_same_remiss_counts_new(ks, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_MISS_K", "2")
    layer = make_layer(ks)
    assert layer._miss_win == 2
    layer.resolve(sel(range(1024)))        # epoch 1
    layer.resolve(sel(range(1024, 1536)))  # epoch 2 stamps its victims
    st = stamps(layer)
    still_out = [b for b in range(2048) if st[b] == 2]
    assert len(still_out) >= 300
    layer.resolve(sel(still_out[-100:]))   # epoch 3: age 1 <= 2 -> evicted (these 100 come back into the ring; the aged set below excludes them)
    assert layer.counters()["misses_evicted"] == 100
    layer.resolve(sel(range(1600, 1650)))  # epoch 4: fresh misses -> fresh victims, stamps move to 4 where the sweep reaches
    st2 = stamps(layer)
    # still stamped exactly epoch 2 AND outside the epoch-3 selection: absent since epoch 2, age >= 3 > k at epoch 5 -> NEW
    aged = [b for b in still_out[:-100] if st2[b] == 2]
    assert aged
    before = layer.counters()
    layer.resolve(sel(aged))
    after = layer.counters()
    assert after["misses_evicted"] == before["misses_evicted"], (before, after)          # age > window: NOT evicted anymore
    assert after["misses_new"] == before["misses_new"] + len(aged), (before, after)      # ... and NEW again
    assert after["misses"] == after["misses_new"] + after["misses_evicted"]


def test_switch_off_keeps_the_plain_counters(ks, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_MISS", "0")
    layer = make_layer(ks)
    assert layer.block_stamp is None
    layer.resolve(sel(range(600)))
    c = layer.counters()
    assert c["misses"] == 600 and c["overflow"] == 0
    assert c["misses_new"] == 0 and c["misses_evicted"] == 0  # the kernel skips the classification beside a null stamp array


def test_coherence_leaves_count_new_not_evicted(ks):
    """Review G1/G2 (probes R2/R3): a foreign invalidation and a whole-map drop are COHERENCE leaves -- neither is space pressure a bigger slot
    ring would take away, so the stamp goes back to -1 (NEW), never to the epoch. Only the clock sweep's victims carry an epoch stamp."""
    import torch

    layer = make_layer(ks)
    layer.resolve(sel(range(64)))                                  # epoch 1: 64 first touches, the ring is 1/16 full
    layer.invalidate_rows(torch.tensor([b * 4 for b in range(16)], dtype=torch.int32))
    layer.resolve(sel(range(64)))                                  # epoch 2: 16 coherence re-misses, no sweep pressure (empty slots everywhere)
    layer.reset()                                                  # live layer: a drop REQUEST (the reset_residency / KV-BACK path)
    layer.resolve(sel(range(64, 96)))                              # epoch 3: the drop lands, 32 fresh blocks
    c = layer.counters()
    assert c["invalidated"] == 16 and c["ring_drops"] == 1, c
    assert c["misses_evicted"] == 0, c                             # not one of the three leaves reads as capacity
    assert c["misses"] == c["misses_new"] + c["misses_evicted"] == 64 + 16 + 32, c
    assert not any(v > 0 for v in stamps(layer)), "epoch stamps outside the clock sweep"


# ------------------------------------------------------------------------------------------------------------------ line / monitor
def _pool(ks, layer):
    import types

    C = ks.pool_class()
    pool = object.__new__(C)
    pool.layer_streams = [layer]
    pool._stream_plan = types.SimpleNamespace(n_slots=SLOTS)
    return pool


def test_counters_line_carries_the_h5_fields_and_the_rounds_stash(ks):
    layer = make_layer(ks)
    pool = _pool(ks, layer)
    assert pool.counters_line() is None  # nothing called yet
    layer.resolve(sel(range(50)))
    line = pool.counters_line()
    assert line is not None and pool._last_line_calls == 1
    for token in ("misses_new=50", "misses_evicted=0", "ev_share=0%", "avg_set=", "resolve~", "copy~"):
        assert token in line, line


# ------------------------------------------------------------------------------------------------------------------ FEATURE-EFFECT kvstream-miss (formhp-d2b1b, review H1)
def _kvm_reset(monkeypatch):
    """The record fresh, the hook's diff baseline fresh, and the window clock wide: a flush from an earlier test's observe must not clear the fed
    samples mid-assert."""
    import flliper.srt.feature_effect_lines as fel
    from flliper.srt import feature_effect as fe

    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "1000000")
    fel._KVM_PREV.pop("p", None)
    f = fe._FEATURES.get("kvstream-miss")
    if f is not None:
        f.clear()
    return fe


def test_kvstream_miss_window_is_the_diff_between_lines(ks, monkeypatch):
    import flliper.srt.feature_effect_lines as fel

    fe = _kvm_reset(monkeypatch)
    fel.kvstream_miss(100, 0, 10, 400, 0, 0)            # the first line only sets the baseline (cumulative sums since boot)
    f = fe._FEATURES["kvstream-miss"]
    try:
        assert not f.samples.get("metric") and f.counters["lines"] == 1
        assert f.verdict_fn(f, 60.0)[0] == "NO_EFFECT"  # no window with misses yet -- nothing to read
        fel.kvstream_miss(200, 80, 30, 1200, 100000, 5000)   # window: 100 misses (80 evicted) over 20 calls, wset +800, resolve +100 us, copy +5 us
        verdict, why, extra = f.verdict_fn(f, 60.0)
        assert verdict == "RING" and "80%" in why, (verdict, why)     # finding, not a grade: the window's misses were mostly capacity pushes
        assert f.samples["metric"] == [0.8] and f.samples["misses_per_call"] == [5.0] and f.samples["avg_set"] == [40.0], f.samples
        assert f.samples["resolve_us"] == [5.0] and f.samples["copy_us"] == [0.25], f.samples   # ns / calls / 1e3 -> ~us
        assert "misses_per_call_p50=5.00" in extra and "avg_set_p50=40.0" in extra and "copy_us_p50=0.25" in extra, extra
        line = fe.line_for(f, 60.0)
        assert "name=kvstream-miss" in line and "metric=evicted_share_of_misses" in line and "verdict=RING" in line, line
    finally:
        f.clear()
    fel.kvstream_miss(300, 80, 50, 1400, 120000, 6000)  # next window: 100 misses, NONE evicted -> the boot sums would have read 40 % and stayed RING
    f = fe._FEATURES["kvstream-miss"]
    try:
        verdict, why, extra = f.verdict_fn(f, 60.0)
        assert verdict == "OVERLAP" and "0%" in why, (verdict, why)   # the window flipped -- only overlap helps THIS load phase
    finally:
        f.clear()


def test_kvstream_miss_holds_without_new_misses(ks, monkeypatch):
    import flliper.srt.feature_effect_lines as fel

    fe = _kvm_reset(monkeypatch)
    fel.kvstream_miss(0, 0, 0, 0, 0, 0)
    fel.kvstream_miss(50, 50, 5, 100, 10000, 10000)     # window: 50 misses, all evicted -> share 1.0
    f = fe._FEATURES["kvstream-miss"]
    try:
        assert f.samples["metric"] == [1.0] and f.verdict_fn(f, 60.0)[0] == "RING"
        fel.kvstream_miss(50, 50, 9, 100, 10000, 10000)  # a line with calls but NO new miss: the baseline moves, nothing is observed
        assert f.samples["metric"] == [1.0] and f.counters["lines"] == 3, (f.samples, f.counters)
    finally:
        f.clear()


def test_counters_line_feeds_kvstream_miss_and_the_poll_does_not(ks, monkeypatch):
    import flliper.srt.feature_effect_lines as fel

    fe = _kvm_reset(monkeypatch)
    layer = make_layer(ks)
    pool = _pool(ks, layer)
    layer.resolve(sel(range(50)))                        # epoch 1: 50 first touches
    assert pool.counters_line() is not None              # the first line: the hook's baseline, no window yet
    f = fe._FEATURES["kvstream-miss"]
    try:
        assert not f.samples.get("metric") and f.counters["lines"] == 1
        for _ in range(4):                               # review G5: the monitor's poll reads -- it must NOT build a line or feed the hook
            tot = pool.counters_read()
            assert tot["calls"] == 1 and tot["misses_new"] == 50
        assert f.counters["lines"] == 1
        layer.resolve(sel(range(60)))                    # epoch 2: 10 new misses (50 hits) -> the next line HAS a window
        line = pool.counters_line()
        assert line is not None and "misses_evicted=0" in line
        assert f.samples["metric"] == [0.0] and f.samples["misses_per_call"] == [10.0], f.samples   # 10 misses / 1 call, none evicted
    finally:
        f.clear()


def test_monitor_emits_every_n_rounds_and_holds_between_them(ks, monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_S", "60")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_ROUNDS", "2")
    layer = make_layer(ks)
    pool = _pool(ks, layer)
    layer.resolve(sel(range(20)))
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_kvstream"):
        t = pool.start_monitor()
        assert t is not None
        deadline = time.monotonic() + 8.0  # first tick ~2 s after the first calls
        while time.monotonic() < deadline and sum("FORMHP-KVSTREAM calls=" in r.getMessage() for r in caplog.records) < 1:
            time.sleep(0.1)
        first = sum("FORMHP-KVSTREAM calls=" in r.getMessage() for r in caplog.records)
        assert first == 1, caplog.text
        t._stop_event.set()
    assert "misses_new=20" in "".join(r.getMessage() for r in caplog.records)
