# SPDX-License-Identifier: Apache-2.0
"""formhp-coldh2d-1031: a second cold-stream call on a layer of the running ring round is a SIDE CALL.

Finding (formb214 c95f46966, TP0, FORMHP-PFHYB / FORMHP-COLDISSUE / FORMHP-PFOVERLAP): every prefill round with a PFHYB MISS RESCUE
(66 rounds, 199678 tokens, 105.6 s = 1891 tok/s, h2d exposed 16.8 s) threw away 160-307 prefetched waves (~807 GB in the boot): the
rescue's second ``cold_stream(layer, rows=rescue)`` found no prefetch, took the least recently used ring group, dropped the whole
cross-layer look-ahead (``_drop_ahead_after``) and re-copied it, its own few copies queued behind it. The 51 rounds without a
rescue: 4534 tok/s, exposed 1.1 s, 0 dropped.

Pinned here (CPU only, one file, plain pytest, never -n):
  * a side call leaves the look-ahead alone (0 dropped, every later wave a hit) and stays exact; with the switch off the old path
    drops (the defect, documented);
  * a side call never moves ``_last_T`` (a failed peer's share comes with T - s0 rows);
  * a new round's first call (layer 0 after the last layer) is never a side call, with or without ``end_round``;
  * side buffers are at most ``side_wave`` experts (double buffered); a buffer OOM takes the old path, counted, exact;
  * on a card the side call copies on its own stream, the compute stream waits its events, the ring's copy stream is not touched;
  * env: FLLIPER_FORMHP_COLD_SIDE_CALL default on, 0 = off; FLLIPER_FORMHP_COLD_SIDE_WAVE.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.srt.layers.moe.formhp_peer_cold import restrict_slots
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

import test_formhp_prefill_stream_1026 as p1  # noqa: E402


def _cs(layers=4, wave=2, ring_slots=12, prefetch=True, side_call=True, side_wave=2):
    arenas = {l: [p1.expert(100 * l + 10 * i + 1) for i in range(p1.E)] for l in range(layers)}
    cs = CS.GpuStreamColdWave(arenas, device="cpu", wave=wave, stream_all_min=1, sub_chunk_rows=8,
                              tier_fn=p1.marlin_dense_tier_fn, pin=False, prefetch=prefetch, ring_slots=ring_slots,
                              side_call=side_call, side_wave=side_wave)
    cs.ring_rows_per_group = 1  # the 12-row test windows take the full depth
    return arenas, cs


MAIN = list(range(8))   # the streamed (host) rows of layer 0
RESCUE = [8, 9]         # the rows the hybrid dropped and then rescued onto the host card


def _round_with_rescue(cs, arenas, seed=40):
    """Layer 0: main call on MAIN, then the rescue's second call on RESCUE (the look-ahead of layers 1.. is queued by then);
    layers 1..3: main calls on every live row. Returns the summed partials per layer."""
    live = {0: MAIN, **{l: list(range(p1.E)) for l in range(1, len(arenas))}}
    cs.live_rows = lambda layer: live[layer]
    out = {}
    h, slots, w = p1.window(seed)
    sl_m, w_m = restrict_slots(slots, w, MAIN, p1.E)
    sl_r, w_r = restrict_slots(slots, w, RESCUE, p1.E)
    a = cs(0, h, sl_m, w_m, rows=MAIN)
    queued = {l: len(v) for l, v in cs._ahead.items()}
    b = cs(0, h, sl_r, w_r, rows=RESCUE)
    out[0] = (a + b, (h, slots, w), queued)
    for layer in range(1, len(arenas)):
        h, slots, w = p1.window(seed + layer)
        out[layer] = (cs(layer, h, slots, w), (h, slots, w), None)
    return out


def test_side_call_keeps_the_look_ahead_and_stays_exact(monkeypatch):
    """Side-call is a WAVE-path feature; with package G the default converter is grouped, so this test pins its subject
    explicitly on the wave form (A/B off) -- the grouped form has its own exactness tests (pkgG file)."""
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_GROUPED_NVFP4", "0")
    arenas, cs = _cs()
    res = _round_with_rescue(cs, arenas)
    assert res[0][2] and sum(res[0][2].values()) == 6  # 6 groups of layer 1.. in flight when the rescue came
    for layer, (got, (h, slots, w), _q) in res.items():
        p1.assert_near(got, p1.dense_reference(arenas[layer], h, slots, w))
    assert cs.stats["side_calls"] == 1 and cs.stats["side_waves"] == 1  # 2 rescue rows, side_wave 2: one wave
    assert cs.stats["prefetch_dropped"] == 0
    assert cs.stats["prefetch_hits"] == 15  # layers 1..3: 5 waves each, all prefetched
    # bit-identical to the same round without any prefetch (the old per-call ring)
    arenas_r, ref = _cs(prefetch=False)
    res_r = _round_with_rescue(ref, arenas_r)
    for layer in res:
        assert torch.equal(res[layer][0], res_r[layer][0])


def test_switch_off_is_the_old_path_which_drops_the_look_ahead():
    arenas, cs = _cs(side_call=False)
    res = _round_with_rescue(cs, arenas)
    for layer, (got, (h, slots, w), _q) in res.items():
        p1.assert_near(got, p1.dense_reference(arenas[layer], h, slots, w))
    assert cs.stats["side_calls"] == 0
    assert cs.stats["prefetch_dropped"] >= 1  # the defect: the rescue gave the queued groups back, they were copied again
    assert cs.stats["prefetched_waves"] > cs.stats["prefetch_hits"]  # copies that no window read (link time thrown away)


def test_side_call_does_not_move_last_T():
    arenas, cs = _cs()
    cs.live_rows = lambda layer: list(range(p1.E))
    h, slots, w = p1.window(50)
    cs(0, h, slots, w)
    assert cs._last_T == 12
    cs(0, h[4:], slots[4:], w[4:], rows=[1, 2])  # a failed peer's share from chunk k on: T - s0 rows
    assert cs.stats["side_calls"] == 1 and cs._last_T == 12


def test_new_round_first_call_is_never_a_side_call():
    arenas, cs = _cs()
    cs.live_rows = lambda layer: list(range(p1.E))
    for layer in range(4):
        h, slots, w = p1.window(60 + layer)
        cs(layer, h, slots, w)
    # no end_round (a round whose last window did not stream): layer 0 of the next round is a MAIN call
    h, slots, w = p1.window(70)
    got = cs(0, h, slots, w)
    p1.assert_near(got, p1.dense_reference(arenas[0], h, slots, w))
    assert cs.stats["side_calls"] == 0 and cs._main_layer == 0
    cs.end_round()
    assert cs._main_layer is None and cs._ring is None


def test_side_buffers_are_bounded_by_side_wave():
    arenas, cs = _cs(side_wave=3)
    cs.live_rows = lambda layer: list(range(p1.E))
    h, slots, w = p1.window(80)
    cs(0, h, slots, w)
    bufs = cs._side_buffers(list(range(7)), tuple(arenas[0][0].gu.shape), tuple(arenas[0][0].down.shape))
    assert len(bufs) == 2 and all(int(a.shape[0]) == 3 and int(b.shape[0]) == 3 for a, b in bufs)
    one = cs._side_buffers([4], tuple(arenas[0][0].gu.shape), tuple(arenas[0][0].down.shape))
    assert len(one) == 1 and int(one[0][0].shape[0]) == 1
    got = cs(0, h, slots, w, rows=list(range(7)))  # 7 rows / 3 = 3 side waves through 2 buffers
    sl, wt = restrict_slots(slots, w, list(range(7)), p1.E)
    p1.assert_near(got, p1.dense_reference(arenas[0], h, sl, wt))
    assert cs.stats["side_waves"] == 3


def test_side_buffer_oom_takes_the_old_path_counted_and_exact(monkeypatch):
    arenas, cs = _cs(side_wave=3)
    real_empty = torch.empty
    armed = [False]
    orig = cs._side_buffers

    def side_buffers(*a):
        armed[0] = True
        try:
            return orig(*a)
        finally:
            armed[0] = False

    def empty(shape, *a, **kw):
        if armed[0]:  # only the side buffers' allocations fail
            raise torch.OutOfMemoryError("test")
        return real_empty(shape, *a, **kw)

    cs._side_buffers = side_buffers
    monkeypatch.setattr(CS.torch, "empty", empty)
    res = _round_with_rescue(cs, arenas)
    monkeypatch.setattr(CS.torch, "empty", real_empty)
    for layer, (got, (h, slots, w), _q) in res.items():
        p1.assert_near(got, p1.dense_reference(arenas[layer], h, slots, w))
    assert cs.stats["side_oom"] == 1 and cs.stats["side_calls"] == 0
    assert cs.stats["prefetch_dropped"] >= 1  # the old path, by name


def test_cuda_side_call_uses_its_own_stream(monkeypatch):
    log = p1._Log()
    St = p1._fake_cuda(monkeypatch, log)
    arenas, cs = _cs()
    cs.cuda = True
    cs._copy_stream = St("copy")
    cs._side_stream = St("side")
    cs._to_device = lambda t: t
    cs.live_rows = lambda layer: MAIN if layer == 0 else list(range(p1.E))
    h, slots, w = p1.window(90)
    sl_m, w_m = restrict_slots(slots, w, MAIN, p1.E)
    cs(0, h, sl_m, w_m, rows=MAIN)
    n0 = len(log)
    sl_r, w_r = restrict_slots(slots, w, RESCUE, p1.E)
    cs(0, h, sl_r, w_r, rows=RESCUE)
    side = log[n0:]
    assert side[0] == ("wait_stream", "side", "cur")  # its buffers were allocated on the compute stream
    assert side[-1] == ("wait_stream", "cur", "side")  # nothing freed while its copy may run
    assert not any(e[0] in ("wait_stream", "wait_event") and e[1] == "copy" for e in side)  # the ring's stream untouched
    rec = [e for e in side if e[0] == "record" and e[2] == "side"]
    assert rec, "the side copy's ordering event is recorded on the side stream"
    waited = {e[2] for e in side if e[0] == "wait_event" and e[1] == "cur"}
    assert {e[1] for e in rec} & waited  # the compute stream waits the side copy's event


def test_env_default_on_and_switch(monkeypatch):
    arenas = {0: p1.arena()}
    monkeypatch.delenv("FLLIPER_FORMHP_COLD_SIDE_CALL", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_COLD_SIDE_WAVE", raising=False)
    cs = CS.cold_stream_from_env(arenas, device="cpu", tier_fn=p1.marlin_dense_tier_fn)
    assert cs.side_call is True and cs.side_wave == CS.DEFAULT_SIDE_WAVE == 16
    assert "side_call=1@16" in cs.describe()
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_SIDE_CALL", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_SIDE_WAVE", "8")
    cs = CS.cold_stream_from_env(arenas, device="cpu", tier_fn=p1.marlin_dense_tier_fn)
    assert cs.side_call is False and cs.side_wave == 8


def test_issue_line_names_the_side_calls():
    arenas, cs = _cs()
    _round_with_rescue(cs, arenas)
    line = cs.issue_line(0)
    assert "side_calls=1" in line and "side_waves=1" in line and "side_oom=0" in line and "side_ms=" in line
