# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-layerwhole-1124 (97): the 5090's stream lands a layer WHOLE at its first call and computes every block of the layer through a look-up
table on the card -- no id read per block. Z1C16: the card's utilisation 8-36 % inside the episode, 840 stream syncs and 1407 waves for 120
layer loads. CPU only: a toy block, a toy tier call; the partials must equal (54)'s per-call stream."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from flliper.srt import formhp_pf2b_lbswap as LS

E, K, CAP = 12, 3, 8            # experts a layer, lanes a token, the block's experts


class _Store:
    def __init__(self):
        self.calls = []

    def get_many(self, keys):
        self.calls.append(list(keys))
        return [torch.full((4,), float(100 * l + e), dtype=torch.float32).view(torch.uint8).clone() for l, e in keys]

    def release_now(self, layer, expert):
        pass


def _tier(blk, h, slots, weights):
    """The toy tier call: token t gets sum over its lanes of weight x (the landed expert's value), lanes with slot -1 give nothing."""
    val = blk.w[:, 0]                                                   # [cap]: one number an expert
    return (torch.where(slots >= 0, val[slots.clamp(min=0).long()], torch.zeros(())) * weights).sum(dim=1, keepdim=True).expand(-1, h.shape[1]).contiguous()


def _wave(monkeypatch, missing=None, cap=CAP):
    store = _Store()
    fw = LS.FormWave(store, lambda l: SimpleNamespace(fields=("w",), exact_off=0), torch.device("cpu"), wave=4, tier_fn=_tier, n_experts=E, cache=cap)
    fw.cache_on = False

    def block(codec):
        if fw.blk is None:
            fw.blk = SimpleNamespace(w=torch.zeros(fw.cap, 4, dtype=torch.float32))
            fw.plan = [(fw.blk.w.view(torch.uint8), 0, 16)]
        return fw.blk

    monkeypatch.setattr(fw, "_block", block)
    fw.missing_fn = missing
    return fw, store


def _batch(seed, resident):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, E, (10, K), generator=g)
    w = torch.rand(10, K, generator=g)
    h = torch.zeros(10, 2)
    want = ~torch.isin(ids, torch.tensor(sorted(resident)))             # the lanes whose expert the card does not hold
    return h, ids, w, want


def test_the_partials_equal_the_per_call_stream_and_a_layer_is_read_once(monkeypatch):
    monkeypatch.delenv(LS.LAYER_WHOLE_ENV, raising=False)
    resident = {0, 1, 2, 3, 4}                                           # 7 of the layer's 12 experts are not on the card: they fit the block of 8
    miss = lambda layer: [e for e in range(E) if e not in resident]     # noqa: E731
    whole, s_w = _wave(monkeypatch, miss)
    old, s_o = _wave(monkeypatch, None)
    uniq = []
    real_unique = torch.unique
    monkeypatch.setattr(torch, "unique", lambda *a, **k: uniq.append(1) or real_unique(*a, **k))
    for layer in (3, 4):
        for blk_no in range(3):
            h, ids, w, want = _batch(10 * layer + blk_no, resident)
            n0 = len(uniq)
            a = whole(layer, h, ids, w, want)
            assert len(uniq) == n0                                       # no id read on the whole-layer path
            b = old(layer, h, ids, w, want)
            assert torch.allclose(a, b) and float(a.abs().sum()) > 0
    # every expert the card does not hold, ONCE a layer -- in waves of ``wave`` (4) records ((102): the file reader's staging block is 128 records;
    # Z1C21 asked it for a layer's ~475 in one call and the pass was aborted)
    assert [len(c) for c in s_w.calls] == [4, 3, 4, 3] and max(len(c) for c in s_w.calls) <= whole.wave
    assert sorted(e for c in s_w.calls[:2] for _l, e in c) == [5, 6, 7, 8, 9, 10, 11] and {l for c in s_w.calls[2:] for l, _e in c} == {4}
    assert len(s_o.calls) > 2                                            # (54): per call what the call's tokens ask for
    st = whole.stats
    assert st["whole"] == 2 and st["waves"] == 4 and st["landed"] == 14 and st["resets"] == 2 and st["sync"] == 0.0 and st["layers"] == 6


def test_a_card_that_lost_an_expert_inside_the_layer_lands_the_layer_again(monkeypatch):
    resident = {0, 1, 2, 3, 4, 5}
    state = {"res": set(resident)}
    whole, s_w = _wave(monkeypatch, lambda layer: [e for e in range(E) if e not in state["res"]])
    old, _s = _wave(monkeypatch, None)
    h, ids, w, want = _batch(1, state["res"])
    assert torch.allclose(whole(2, h, ids, w, want), old(2, h, ids, w, want))
    state["res"].discard(5)                                              # a lend moved expert 5 off the card between two blocks of the layer
    h, ids, w, want = _batch(2, state["res"])
    assert torch.allclose(whole(2, h, ids, w, want), old(2, h, ids, w, want))
    assert [len(c) for c in s_w.calls] == [4, 2, 4, 3] and whole.stats["whole"] == 2      # 6 records, then the layer again with 7
    h, ids, w, want = _batch(3, state["res"])
    whole(2, h, ids, w, want)
    assert len(s_w.calls) == 4                                           # nothing changed: the layer stays landed


def test_a_layer_that_does_not_fit_the_block_and_the_switch_take_the_per_call_stream(monkeypatch):
    resident = {0}                                                       # 11 experts missing, the block holds 8
    whole, s_w = _wave(monkeypatch, lambda layer: [e for e in range(E) if e not in resident])
    old, _s = _wave(monkeypatch, None)
    for n in range(2):
        h, ids, w, want = _batch(40 + n, resident)
        assert torch.allclose(whole(6, h, ids, w, want), old(6, h, ids, w, want))
    assert whole.stats.get("whole", 0) == 0 and whole._whole_skip == 6 and all(len(c) <= 8 for c in s_w.calls)
    monkeypatch.setenv(LS.LAYER_WHOLE_ENV, "0")
    assert not LS.layer_whole_on()
    resident = {0, 1, 2, 3, 4}
    off, s_off = _wave(monkeypatch, lambda layer: [e for e in range(E) if e not in resident])
    h, ids, w, want = _batch(7, resident)
    off(1, h, ids, w, want)
    assert off.stats.get("whole", 0) == 0 and off.stats["sync"] >= 0.0 and off._lut is None


def test_no_wanted_lane_gives_zeros_not_a_device_read(monkeypatch):
    resident = set(range(5))
    whole, s_w = _wave(monkeypatch, lambda layer: [e for e in range(E) if e not in resident])
    ids = torch.zeros(4, K, dtype=torch.long)                            # every lane's expert is resident
    y = whole(0, torch.zeros(4, 2), ids, torch.ones(4, K), torch.zeros(4, K, dtype=torch.bool))
    assert y.shape == (4, 2) and float(y.abs().sum()) == 0.0


# -- formhp-pf2b-layerahead-1124 (111): the next layer is landed into a SECOND block while the card computes the current one -----------------------------
LAYERS = [3, 4, 5]


def _ahead(monkeypatch, resident_of, measured=True, build=True):
    store = _Store()
    fw = LS.FormWave(store, lambda l: SimpleNamespace(fields=("w",), exact_off=0), torch.device("cpu"), wave=4, tier_fn=_tier, n_experts=E, cache=CAP)
    fw.cache_on = False

    def new_block(codec):
        blk = SimpleNamespace(w=torch.zeros(fw.cap, 4, dtype=torch.float32))
        return blk, [(blk.w.view(torch.uint8), 0, 16)]

    monkeypatch.setattr(fw, "_new_block", new_block)
    monkeypatch.setattr(LS, "_room_measured", lambda: measured)                   # (117) the second block only in a measured episode
    miss = lambda layer: [e for e in range(E) if e not in resident_of(layer)]     # noqa: E731
    nxt = lambda layer: LAYERS[(LAYERS.index(layer) + 1) % len(LAYERS)]           # noqa: E731
    fw.missing_fn = miss
    fw.next_fn = lambda layer: (nxt(layer), miss(nxt(layer)))
    if build:
        fw.prepare(LAYERS[0])                                                     # the stage's build: both blocks (formhp_pf2b_exec._lb_stream_block)
    return fw, store


def test_111_the_next_layer_is_landed_ahead_and_taken_at_its_first_call(monkeypatch):
    monkeypatch.delenv(LS.LAYER_AHEAD_ENV, raising=False)
    monkeypatch.delenv(LS.LAYER_WHOLE_ENV, raising=False)
    resident = {0, 1, 2, 3, 4}
    fw, st = _ahead(monkeypatch, lambda layer: resident)
    old, _s = _wave(monkeypatch, None)
    seen = []
    for pas in range(2):
        for layer in LAYERS:
            for blk_no in range(3):
                h, ids, w, want = _batch(100 * pas + 10 * layer + blk_no, resident)
                n0 = len(st.calls)
                assert torch.allclose(fw(layer, h, ids, w, want), old(layer, h, ids, w, want))
                seen.append((pas, layer, blk_no, sorted({l for c in st.calls[n0:] for l, _e in c})))
    # the very first call lands its own layer and the next one; every later first call of a layer TAKES what was landed ahead and lands only the
    # layer after it (after the pass's last layer: the first layer of the next pass); the other blocks of a layer read nothing
    assert seen[0] == (0, 3, 0, [3, 4])
    assert [x[3] for x in seen if x[2] == 0][1:] == [[5], [3], [4], [5], [3]]
    assert all(x[3] == [] for x in seen if x[2] != 0)
    s_ = fw.stats
    assert s_["ahead_hits"] == 5 and s_.get("ahead_miss", 0) == 0 and s_["resets"] == 1 and s_["whole"] == 6 and s_["landed"] == 7 * 7
    assert fw.blk is not None and fw.blk2 is not None and fw.blk is not fw.blk2
    assert fw.close() == 2 * CAP * 16 and fw.blk is None and fw.blk2 is None and fw._ahead is None      # both blocks go back with the episode


def test_111_a_card_that_lost_an_expert_since_lands_the_layer_again_at_its_first_call(monkeypatch):
    state = {"res": {0, 1, 2, 3, 4, 5}}
    fw, st = _ahead(monkeypatch, lambda layer: state["res"])
    old, _s = _wave(monkeypatch, None)
    h, ids, w, want = _batch(1, state["res"])
    assert torch.allclose(fw(3, h, ids, w, want), old(3, h, ids, w, want))           # lands 3, and 4 ahead with 6 experts
    state["res"].discard(5)                                                          # a lend moved expert 5 off the card
    h, ids, w, want = _batch(2, state["res"])
    n0 = len(st.calls)
    assert torch.allclose(fw(4, h, ids, w, want), old(4, h, ids, w, want))
    assert fw.stats["ahead_miss"] == 1 and fw.stats.get("ahead_hits", 0) == 0
    assert sorted({l for c in st.calls[n0:] for l, _e in c}) == [4, 5]               # layer 4 again (7 experts), then 5 ahead
    h, ids, w, want = _batch(3, state["res"])
    assert torch.allclose(fw(5, h, ids, w, want), old(5, h, ids, w, want)) and fw.stats["ahead_hits"] == 1


def test_111_the_switch_off_keeps_one_block(monkeypatch):
    monkeypatch.setenv(LS.LAYER_AHEAD_ENV, "0")
    resident = {0, 1, 2, 3, 4}
    fw, st = _ahead(monkeypatch, lambda layer: resident)
    old, _s = _wave(monkeypatch, None)
    for layer in LAYERS:
        h, ids, w, want = _batch(layer, resident)
        n0 = len(st.calls)
        assert torch.allclose(fw(layer, h, ids, w, want), old(layer, h, ids, w, want))
        assert {l for c in st.calls[n0:] for l, _e in c} == {layer}
    assert fw.blk2 is None and fw.stats.get("ahead_hits", 0) == 0 and fw.close() == CAP * 16


def test_111_the_second_block_is_allocated_with_the_first_at_the_stages_build(monkeypatch):
    monkeypatch.delenv(LS.LAYER_AHEAD_ENV, raising=False)
    monkeypatch.delenv(LS.LAYER_WHOLE_ENV, raising=False)
    fw, _st = _ahead(monkeypatch, lambda layer: {0}, build=False)
    assert fw.prepare(3) is True and fw.blk is not None and fw.blk2 is not None and fw.prepare(3) is False
    monkeypatch.setenv(LS.LAYER_AHEAD_ENV, "0")
    fw2, _st2 = _ahead(monkeypatch, lambda layer: {0}, build=False)
    assert fw2.prepare(3) is True and fw2.blk2 is None


def test_117_the_boots_first_episode_has_one_block_and_nothing_is_allocated_from_the_stream(monkeypatch):
    """Z1C31: the boot's first episode (the room on today's ask) had no bytes for the second block -- the allocation at the
    build failed, every layer tried again, the pass ended in 46 OOM lines."""
    monkeypatch.delenv(LS.LAYER_AHEAD_ENV, raising=False)
    monkeypatch.delenv(LS.LAYER_WHOLE_ENV, raising=False)
    resident = {0, 1, 2, 3, 4}
    fw, st = _ahead(monkeypatch, lambda layer: resident, measured=False)
    assert fw.blk is not None and fw.blk2 is None and not LS.ahead_booked()
    made = []
    monkeypatch.setattr(fw, "_new_block", lambda codec: made.append(1) or (_ for _ in ()).throw(AssertionError("an allocation from the stream")))
    old, _s = _wave(monkeypatch, None)
    for layer in LAYERS:
        h, ids, w, want = _batch(layer, resident)
        n0 = len(st.calls)
        assert torch.allclose(fw(layer, h, ids, w, want), old(layer, h, ids, w, want))
        assert {l for c in st.calls[n0:] for l, _e in c} == {layer}                 # each layer at its first call, none ahead
    assert made == [] and fw.stats.get("ahead_hits", 0) == 0
    # a measured episode whose second block cannot be had: the same form, said once, nothing raised
    fw3, _st3 = _ahead(monkeypatch, lambda layer: resident, build=False)
    n = []

    def new_block(codec):
        n.append(1)
        if len(n) == 2:
            raise RuntimeError("CUDA out of memory (the second block)")
        blk = SimpleNamespace(w=torch.zeros(fw3.cap, 4, dtype=torch.float32))
        return blk, [(blk.w.view(torch.uint8), 0, 16)]

    monkeypatch.setattr(fw3, "_new_block", new_block)
    assert fw3.prepare(3) is True and fw3.blk is not None and fw3.blk2 is None
    h, ids, w, want = _batch(3, resident)
    assert torch.allclose(fw3(3, h, ids, w, want), old(3, h, ids, w, want)) and len(n) == 2


def test_121_blocks_the_build_left_to_the_first_wave_are_made_there_once(monkeypatch):
    """Z1C36: the blocks were allocated at the build while today's kept pass pool (4288 MiB) still held its bytes -- the pass's first
    allocation behind them failed ("tried 112 MiB with 63 MiB free")."""
    monkeypatch.delenv(LS.LAYER_AHEAD_ENV, raising=False)
    monkeypatch.delenv(LS.LAYER_WHOLE_ENV, raising=False)
    resident = {0, 1, 2, 3, 4}
    fw, st = _ahead(monkeypatch, lambda layer: resident, build=False)        # the build did NOT allocate
    fw.lazy2 = True
    old, _s = _wave(monkeypatch, None)
    assert fw.blk is None and fw.blk2 is None
    for i, layer in enumerate(LAYERS):
        h, ids, w, want = _batch(layer, resident)
        assert torch.allclose(fw(layer, h, ids, w, want), old(layer, h, ids, w, want))
        assert fw.blk is not None and fw.blk2 is not None and fw.lazy2 is False     # both blocks from the first wave on
    assert fw.stats["ahead_hits"] == 2
    # a second block that cannot be had there: once, named, the episode goes on without a layer ahead
    fw3, _st3 = _ahead(monkeypatch, lambda layer: resident, build=False)
    fw3.lazy2 = True
    n = []

    def new_block(codec):
        n.append(1)
        if len(n) >= 2:
            raise RuntimeError("CUDA out of memory (the second block)")
        blk = SimpleNamespace(w=torch.zeros(fw3.cap, 4, dtype=torch.float32))
        return blk, [(blk.w.view(torch.uint8), 0, 16)]

    monkeypatch.setattr(fw3, "_new_block", new_block)
    for layer in LAYERS:
        h, ids, w, want = _batch(layer, resident)
        assert torch.allclose(fw3(layer, h, ids, w, want), old(layer, h, ids, w, want))
    assert len(n) == 2 and fw3.blk2 is None and fw3.stats.get("ahead_hits", 0) == 0


# -- formhp-pf2b-lanecopy-1124 (123): the copies of a layer landed ahead are one job of the swap engine's lane ------------------------------------------
class _FakeStream:
    cuda_stream = 77

    def __init__(self):
        self.waits = 0

    def wait_stream(self, other):
        self.waits += 1


class _FakeEvent:
    def record(self, stream=None):
        pass


def _lane_rig(monkeypatch, resident, pinned=True, fail_job=False):
    import contextlib
    import ctypes

    from flliper.srt.layers.moe import formhp_swap_engine as SE

    fw, st = _ahead(monkeypatch, lambda layer: resident)
    eng = SimpleNamespace(jobs={}, submitted=[], after=[], waited=[], released=[], seq=[0])

    def submit_async(dev, host, ops, what, stream=None):
        for op in ops:                                      # the lane's copies, done at once here
            ctypes.memmove(int(op["dst"]), int(op["src"]), int(op["width"]))
        eng.seq[0] += 1
        eng.jobs[eng.seq[0]] = int(ops.shape[0])
        eng.submitted.append((what, int(ops.shape[0]), stream))
        return eng.seq[0]

    monkeypatch.setattr(SE, "submit_async", submit_async)
    monkeypatch.setattr(SE, "async_after", lambda h, stream, what="": eng.after.append(h) or (not fail_job))
    monkeypatch.setattr(SE, "async_wait", lambda h: eng.waited.append(h) or True)
    monkeypatch.setattr(SE, "async_release", lambda h: eng.released.append(h))
    cs, compute = _FakeStream(), _FakeStream()
    monkeypatch.setattr(fw, "_copy_stream", lambda: cs)
    monkeypatch.setattr(fw, "_lane_device_ok", lambda plan: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: compute)
    monkeypatch.setattr(torch.cuda, "stream", lambda s_: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    st.pinned_now = lambda keys: [bool(pinned)] * len(keys)
    st.rel_after, st.rel_now = [], []
    st.release_after = lambda layer, expert, ev: st.rel_after.append((int(layer), int(expert)))
    st.release_now = lambda layer, expert: st.rel_now.append((int(layer), int(expert)))
    return fw, st, eng, cs


def test_123_a_layer_landed_ahead_is_one_lane_job_taken_at_its_first_call(monkeypatch):
    """Z1C36: "land=5655" ms for 141.2 GiB = the bus's 25 GiB/s -- the pass's thread sat in the copy calls 1.41 s of 2.28 s per piece."""
    monkeypatch.setenv(LS.LANE_COPY_ENV, "1")              # (123b) the lane is off by default since Z1C47
    resident = {0, 1, 2, 3, 4}
    fw, st, eng, cs = _lane_rig(monkeypatch, resident)
    old, _s = _wave(monkeypatch, None)
    for layer in LAYERS + LAYERS[:1]:
        h, ids, w, want = _batch(layer, resident)
        assert torch.allclose(fw(layer, h, ids, w, want), old(layer, h, ids, w, want))
    # layer 3 itself on the pass's stream; 4, 5, 3 (the next pass) and 4 again as lane jobs of 7 records x 1 field, each taken by the layer's
    # first call (the compute stream waits for the job, the records go back behind it)
    assert [x[:2] for x in eng.submitted] == [("pf2b_ahead", 7)] * 4 and all(x[2] == 77 for x in eng.submitted)
    assert eng.after == [1, 2, 3] and eng.released == [1, 2, 3] and eng.waited == []
    assert fw.stats["lane"] == 4 and fw.stats["ahead_hits"] == 3 and len(st.rel_after) == 3 * 7 and cs.waits >= 4
    assert sorted({l for l, _e in st.rel_after}) == [3, 4, 5]
    # the episode's end: the job nobody took is waited for, its records go back, both blocks are released
    fw.close()
    assert eng.waited == [4] and eng.released == [1, 2, 3, 4] and len([k for k in st.rel_now if k[0] == 4]) == 7


def test_123_what_is_not_pinned_a_failed_job_and_the_switch_take_the_old_way(monkeypatch):
    monkeypatch.setenv(LS.LANE_COPY_ENV, "1")              # (123b) the lane is off by default since Z1C47
    resident = {0, 1, 2, 3, 4}
    old, _s = _wave(monkeypatch, None)
    # a record that would come from the file reader: the pass's thread lands the layer itself, on the copies' stream
    fw, st, eng, _cs = _lane_rig(monkeypatch, resident, pinned=False)
    for layer in LAYERS:
        h, ids, w, want = _batch(layer, resident)
        assert torch.allclose(fw(layer, h, ids, w, want), old(layer, h, ids, w, want))
    assert eng.submitted == [] and fw.stats["lane_unpinned"] == 3 and fw.stats["ahead_hits"] == 2 and fw.stats.get("lane", 0) == 0
    # a lane job that failed: the layer is landed again at its first call -- the values are right, the miss is counted
    fw, st, eng, _cs = _lane_rig(monkeypatch, resident, fail_job=True)
    for layer in LAYERS:
        h, ids, w, want = _batch(10 + layer, resident)
        assert torch.allclose(fw(layer, h, ids, w, want), old(layer, h, ids, w, want))
    assert fw.stats["lane_failed"] == 2 and fw.stats.get("ahead_hits", 0) == 0 and fw.stats["resets"] == 3
    # the switch off -- the DEFAULT since (123b): (111)'s form
    monkeypatch.delenv(LS.LANE_COPY_ENV)
    assert not LS.lane_copy_on()
    fw, st, eng, _cs = _lane_rig(monkeypatch, resident)
    for layer in LAYERS:
        h, ids, w, want = _batch(20 + layer, resident)
        assert torch.allclose(fw(layer, h, ids, w, want), old(layer, h, ids, w, want))
    assert eng.submitted == [] and fw.stats["ahead_hits"] == 2


# -- (130) the copies landed ahead wait for the block's last reader ------------------------------------------------------------------------------
class _EvStream(_FakeStream):
    def __init__(self, sid=77):
        super().__init__()
        self.cuda_stream, self.ev_waits, self.syncs = sid, [], 0

    def wait_event(self, ev):
        self.ev_waits.append(ev)

    def synchronize(self):
        self.syncs += 1


def _card_rig(monkeypatch, resident, **kw):
    """The lane rig as on a card: the stream's device says "cuda" (the fakes above stand for torch.cuda), the dependency stream has its own id."""
    fw, st, eng, _cs = _lane_rig(monkeypatch, resident, **kw)
    cs, compute, dep = _EvStream(78), _EvStream(77), _EvStream(99)
    monkeypatch.setattr(fw, "_copy_stream", lambda: cs)
    monkeypatch.setattr(fw, "_dep_stream", lambda: dep)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: compute)
    fw.device = SimpleNamespace(type="cuda")
    fw._cstream = cs
    return fw, st, eng, cs, compute, dep


def test_130_the_copies_of_the_next_layer_wait_for_the_blocks_last_reader_not_for_the_compute_stream(monkeypatch):
    """Z1C42: 72.8 ms a layer call with the copies on the pass's thread, 77.6-84.7 ms as a lane job -- both started only when the
    card had finished the CURRENT layer's attention (the compute stream "as it stands"), though the block was last read a layer before."""
    monkeypatch.setenv(LS.LANE_COPY_ENV, "1")              # (123b) the lane is off by default since Z1C47
    monkeypatch.delenv(LS.AHEAD_EARLY_ENV, raising=False)
    resident = {0, 1, 2, 3, 4}
    old, _s = _wave(monkeypatch, None)
    fw, st, eng, cs, compute, dep = _card_rig(monkeypatch, resident)
    for layer in LAYERS + LAYERS:
        h, ids, w, want = _batch(layer, resident)
        assert torch.allclose(fw(layer, h, ids, w, want), old(layer, h, ids, w, want))
    # the first copies ahead go into a block nobody has read yet: the compute stream as it stands (77). Every later one into the block the layer
    # BEFORE the current one was computed from: the job is put behind that block's event, on the dependency stream (99)
    streams = [x[2] for x in eng.submitted]
    assert streams[0] == 77 and streams[1:] == [99] * (len(streams) - 1) and len(streams) == 6
    assert len(dep.ev_waits) == 5 and len(cs.ev_waits) == 5 and fw.stats["ahead_early"] == 5 and fw.stats["ahead_hits"] == 5
    assert len(set(map(id, dep.ev_waits))) == 5, "every job waits for its OWN block's last reader"
    # the switch off: the compute stream, as before
    monkeypatch.setenv(LS.AHEAD_EARLY_ENV, "0")
    fw, st, eng, cs, compute, dep = _card_rig(monkeypatch, resident)
    for layer in LAYERS + LAYERS:
        h, ids, w, want = _batch(30 + layer, resident)
        assert torch.allclose(fw(layer, h, ids, w, want), old(layer, h, ids, w, want))
    assert [x[2] for x in eng.submitted] == [77] * 6 and not dep.ev_waits and not cs.ev_waits and fw.stats.get("ahead_early", 0) == 0


def test_130_the_copies_issued_by_the_pass_wait_for_the_event_too_and_the_per_call_stream_forgets_them(monkeypatch):
    monkeypatch.setenv(LS.LANE_COPY_ENV, "0")
    monkeypatch.delenv(LS.AHEAD_EARLY_ENV, raising=False)
    resident = {0, 1, 2, 3, 4}
    old, _s = _wave(monkeypatch, None)
    fw, st, eng, cs, compute, dep = _card_rig(monkeypatch, resident)
    for layer in LAYERS + LAYERS:
        h, ids, w, want = _batch(40 + layer, resident)
        assert torch.allclose(fw(layer, h, ids, w, want), old(layer, h, ids, w, want))
    assert eng.submitted == [] and len(cs.ev_waits) == 5 and cs.waits == 1, "one wait for the compute stream (the first block), then the blocks' events"
    assert fw._free_ev, "the blocks' last readers are known"
    # (54)'s per-call stream reads the block without an event: what is known is forgotten, the next copies wait for the compute stream
    fw.missing_fn = None
    h, ids, w, want = _batch(50, resident)
    fw(LAYERS[0], h, ids, w, want)
    assert fw._free_ev == {}


# -- (129) the 5090's layer cycle, one run with the card drained between the parts ----------------------------------------------------------------
def test_129_one_run_through_the_layers_is_timed_part_by_part_and_only_on_the_switch(monkeypatch, caplog):
    import logging

    resident = {0, 1, 2, 3, 4}
    old, _s = _wave(monkeypatch, None)
    monkeypatch.delenv(LS.HOST_TIMES_ENV, raising=False)
    fw, st, eng, cs, compute, dep = _card_rig(monkeypatch, resident)
    fw.layers = list(LAYERS)
    for layer in LAYERS * 3:
        h, ids, w, want = _batch(60 + layer, resident)
        fw(layer, h, ids, w, want)
    assert compute.syncs == 0 and fw._ht == [], "without the switch the pass never waits for the card"
    monkeypatch.setenv(LS.HOST_TIMES_ENV, "1")
    fw, st, eng, cs, compute, dep = _card_rig(monkeypatch, resident)
    fw.layers = list(LAYERS)
    for i, layer in enumerate(LAYERS * 3):
        h, ids, w, want = _batch(70 + layer, resident)
        assert torch.allclose(fw(layer, h, ids, w, want), old(layer, h, ids, w, want))
        if i == len(LAYERS) - 1:
            assert fw._ht == [] and compute.syncs == 1, "the first run is not timed (only its end is taken)"
    assert [int(x[0]) for x in fw._ht] == list(LAYERS), "exactly the SECOND run through the layers"
    assert all(len(x) == 4 and x[1] >= 0.0 and x[2] >= 0.0 and x[3] >= 0.0 for x in fw._ht) and fw._ht[0][1] > 0.0
    n = compute.syncs
    assert n >= 1 + 3 * len(LAYERS) and cs.syncs >= len(LAYERS)
    with caplog.at_level(logging.INFO):
        fw.close()
    line = [r.getMessage() for r in caplog.records if "5090 layer cycle" in r.getMessage()]
    assert len(line) == 1 and f"layers={len(LAYERS)}" in line[0] and "copy_wait_ms=" in line[0] and fw._ht == []
