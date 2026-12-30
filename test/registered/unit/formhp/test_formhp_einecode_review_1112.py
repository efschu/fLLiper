# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode review conditions H1, V1, V2 (review of 5bd2ae9933, decision 12.11.). (B1 / B2: test_formhp_einecode_b1b2_graphlib_1112.py; P1: test_formhp_v100_vramask_1110.py.)

H1  ``V100Stage._state_in`` allocated the new STATE_IN buffer BEFORE the old reference fell (old + new alive at the pass's longest prefix). Now ``_state_buf_for`` lets the old one go first,
    inside the quiet window.
V1  ``V100Peer._pf_row`` read the decode row back from the device (``g2l[li].cpu()``: a synchronous D2H per layer and chunk) and uploaded with a pageable ``.to(dev)``. Now the row is built
    from the HOST tables (``ing.state`` / ``ing.owner`` + tier map; LANDED / LIVE like ``sync_g2l``) and goes up non-blocking from a pinned RING row (allocated once, one event per slot).
V2  the arena's release fence covered the round stream and the calling thread's, not the stream of an eager pass on ANOTHER thread. Now every expert pass records an event on the stream
    it ran on and ``before_unclaim`` returns those events (they join the fence).
MUTANTS (pytest.raises on the pin): the old order of H1; a row built from the device (a read of ``lib.g2l``); a ring that overwrites a pending slot; ``_partial`` without its event."""

from __future__ import annotations

import contextlib
import types
import weakref

import numpy as np
import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

from flliper.srt import formhp_pf2b_compute_1cat as VS  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat as A  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as VP  # noqa: E402


# ------------------------------------------------------------------------------------------------------------------------------------------------ H1
def _stage_stub(old):
    ops = types.SimpleNamespace(stream_ctx=contextlib.nullcontext)
    return types.SimpleNamespace(dev=torch.device("cpu"), _state_buf=old, ops=ops, in_quiet=lambda reason: contextlib.nullcontext())


def _watch_alloc(monkeypatch, old):
    ref = weakref.ref(old)
    seen = []
    real = torch.empty

    def spy(*a, **k):
        if a and a[0] == 4096:
            seen.append(ref() is None)       # is the OLD buffer gone when the new one is allocated?
        return real(*a, **k)

    monkeypatch.setattr(torch, "empty", spy)
    return seen


def test_h1_the_old_state_buffer_falls_before_the_new_one_is_allocated(monkeypatch):
    old = torch.empty(1024, dtype=torch.uint8)
    st = _stage_stub(old)
    seen = _watch_alloc(monkeypatch, old)
    del old
    got = VS.V100Stage._state_buf_for(st, 4096, 4000)
    assert seen == [True], "the old buffer was still referenced while the new one was allocated"
    assert got.numel() == 4096 and st._state_buf is got


def test_h1_a_buffer_that_is_big_enough_stays(monkeypatch):
    big = torch.empty(8192, dtype=torch.uint8)
    st = _stage_stub(big)
    assert VS.V100Stage._state_buf_for(st, 8192, 100) is big
    assert VS.V100Stage._state_buf_for(_stage_stub(None), 4096, 4096).numel() == 4096     # the first one


def test_mutant_h1_the_old_order_is_red(monkeypatch):
    import sys

    src = open(VS.__file__).read()
    drop = "                    self._state_buf = buf = None\n"
    assert src.count(drop) == 1
    mod = types.ModuleType("_mut_h1_compute_1cat")
    mod.__file__ = VS.__file__
    sys.modules[mod.__name__] = mod
    try:
        exec(compile(src.replace(drop, ""), VS.__file__, "exec"), mod.__dict__)
        old = torch.empty(1024, dtype=torch.uint8)
        st = _stage_stub(old)
        seen = _watch_alloc(monkeypatch, old)
        del old
        mod.V100Stage._state_buf_for(st, 4096, 4000)
        with pytest.raises(AssertionError):
            assert seen == [True]
    finally:
        sys.modules.pop(mod.__name__, None)


# ------------------------------------------------------------------------------------------------------------------------------------------------ V1
class _NoDeviceG2l:
    """lib.g2l whose every use except ``shape`` raises: a row built from the host tables never touches the device tensor."""

    shape = (3, 16)

    def __getattr__(self, name):
        raise AssertionError(f"the prefill row read the device g2l ({name})")

    def __getitem__(self, k):
        raise AssertionError("the prefill row read the device g2l (index)")


def _peer(state, owner, tier_of, tier=2, pf_tiers=(3,), experts=None, ing=True):
    lib = types.SimpleNamespace(g2l=_NoDeviceG2l(), li={0: 0, 1: 1, 2: 2}, experts=experts or {0: [], 1: [], 2: []})
    ingest = types.SimpleNamespace(state={0: np.asarray(state[0]), 1: np.asarray(state[1]), 2: np.asarray(state[2])},
                                   owner={0: np.asarray(owner[0]), 1: np.asarray(owner[1]), 2: np.asarray(owner[2])}) if ing else None
    return types.SimpleNamespace(lib=lib, ing=ingest, tier_of=tier_of, tier=tier, pf_tiers=tuple(pf_tiers), dev=torch.device("cpu"))


def _old_row(p, L, g2l_row):
    """The pre-V1 derivation: the decode row read back from the device, + the held experts of pf_tiers (state != FREE)."""
    row = g2l_row.clone()
    sta, own = p.ing.state[L], p.ing.owner[L]
    for l in np.nonzero(sta != 0)[0]:
        e = int(own[l])
        if e >= 0 and int(p.tier_of[L, e]) in p.pf_tiers:
            row[e] = int(l)
    return row


def _arena_decode_row(p, L):
    """What ``V100Ingest.sync_g2l`` leaves on the device for this layer: LANDED / LIVE slots whose expert has this card's tier."""
    row = torch.full((16,), -1, dtype=torch.int32)
    for l in np.nonzero((p.ing.state[L] == A.LANDED) | (p.ing.state[L] == A.LIVE))[0]:
        e = int(p.ing.owner[L][l])
        if int(p.tier_of[L, e]) == p.tier:
            row[e] = int(l)
    return row


@pytest.mark.parametrize("seed", range(8))
def test_v1_the_row_from_the_host_tables_is_the_row_of_the_device_read(seed):
    r = np.random.RandomState(seed)
    n_slots = 24
    tier_of = r.randint(1, 5, size=(3, 16)).astype(np.int64)
    state, owner = [], []
    for L in range(3):                       # one owner per held slot, an expert held by at most one slot of its layer; the arena's invariant after sync_g2l:
        k = int(r.randint(0, 17))            # LIVE <=> routed <=> the tier map gives the expert THIS card's tier (2); a LANDED expert has another tier
        s_ = np.zeros(n_slots, dtype=np.int64)
        o_ = np.full(n_slots, -1, dtype=np.int64)
        slots = r.permutation(n_slots)[:k]
        s_[slots] = r.randint(1, 3, size=k)             # LANDED / LIVE
        o_[slots] = r.permutation(16)[:k]
        for l in slots:
            e = int(o_[l])
            tier_of[L, e] = 2 if s_[l] == A.LIVE else int(r.choice([1, 3, 4]))
        state.append(s_)
        owner.append(o_)
    p = _peer(state, owner, tier_of, tier=2, pf_tiers=(3, 4))
    for L in range(3):
        got = VP.V100Peer._pf_row(p, L)
        want = _old_row(p, L, _arena_decode_row(p, L))
        assert got.dtype == torch.int32 and got.tolist() == want.tolist(), (seed, L)


def test_v1_a_lent_slot_is_never_named_in_the_view():
    state = [[A.LIVE, A.LANDED, A.LENT, A.FREE], [0], [0]]
    owner = [[5, 6, 7, -1], [-1], [-1]]
    tier_of = np.full((3, 16), 2, np.int64)
    tier_of[0, 6] = 3        # a mirrored tier's expert, LANDED here
    tier_of[0, 7] = 3        # a mirrored tier's expert in a LENT slot: its rows are un-mapped
    p = _peer(state, owner, tier_of, tier=2, pf_tiers=(3,))
    row = VP.V100Peer._pf_row(p, 0).tolist()
    assert row[5] == 0 and row[6] == 1 and row[7] == -1, row         # live decode expert, landed mirror expert; the lent one is NOT named


def test_v1_a_seat_without_a_slot_table_uses_the_static_expert_list():
    tier_of = np.full((3, 16), 9, np.int64)
    tier_of[0, 3] = 2
    tier_of[0, 4] = 3
    p = _peer([[0], [0], [0]], [[-1], [-1], [-1]], tier_of, tier=2, pf_tiers=(3,), experts={0: [3, 4, -1], 1: [], 2: []}, ing=False)
    assert VP.V100Peer._pf_row(p, 0).tolist()[:6] == [-1, -1, -1, 0, 1, -1]


def test_mutant_v1_a_row_read_from_the_device_is_red():
    p = _peer([[A.LIVE], [0], [0]], [[1], [-1], [-1]], np.full((3, 16), 2, np.int64))
    src = open(VP.__file__).read()
    a = src.index("    def _pf_row(self, L: int)")
    b = src.index("    def _sync_g2l_pf(self, layers)")
    body = src[a:b].replace("        E = int(self.lib.g2l.shape[1])\n        row = np.full(E, -1, dtype=np.int32)\n",
                            "        row = self.lib.g2l[self.lib.li[L]].detach().cpu().clone().numpy()\n        E = row.shape[0]\n")
    assert body != src[a:b]
    ns = dict(VP.__dict__)
    exec(compile("class _M:\n" + body.split("    def _pf_upload")[0], VP.__file__, "exec"), ns)
    with pytest.raises(AssertionError, match="read the device g2l"):
        ns["_M"]._pf_row(p, 0)
    VP.V100Peer._pf_row(p, 0)         # the real one does not raise


# ---- the pinned ring + the non-blocking upload (fake CUDA: events with a controllable ``query``, ``pin_memory`` a no-op)
class _Ev:
    def __init__(self, *a, **k):
        self.done = True
        self.recorded = 0

    def record(self, stream=None):
        self.recorded += 1
        self.done = False             # pending until the test completes it
        self.stream = stream

    def query(self):
        return self.done


@pytest.fixture
def fake_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: self)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: types.SimpleNamespace(cuda_stream=77))
    return None


def _cuda_peer():
    return types.SimpleNamespace(dev=types.SimpleNamespace(type="cuda"), stats={})


def test_v1_the_upload_goes_through_a_ring_row_and_is_non_blocking(fake_cuda, monkeypatch):
    p = _cuda_peer()
    dst = torch.full((16,), -9, dtype=torch.int32)
    copies = []
    real = torch.Tensor.copy_

    def spy(self, src, non_blocking=False):
        copies.append(non_blocking)
        return real(self, src, non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", spy)
    row = torch.arange(16, dtype=torch.int32)
    VP._pf_upload(p, dst, row)
    assert dst.tolist() == list(range(16)) and True in copies, copies
    ring = p._pf_ring
    assert isinstance(ring, VP._PinRing) and ring.ev[0].recorded == 1 and ring.ev[0].stream.cuda_stream == 77, "an event behind the copy, on the current stream"


def test_v1_a_pending_ring_slot_is_never_overwritten_and_the_fallback_is_counted(fake_cuda):
    p = _cuda_peer()
    ring = p._pf_ring = VP._PinRing(16, slots=2)
    d = [torch.zeros(16, dtype=torch.int32) for _ in range(3)]
    rows = [torch.full((16,), 100 + i, dtype=torch.int32) for i in range(3)]
    VP._pf_upload(p, d[0], rows[0])           # slot 0, pending
    VP._pf_upload(p, d[1], rows[1])           # slot 1, pending
    held0 = ring.rows[0].clone()
    VP._pf_upload(p, d[2], rows[2])           # ring full: the slot 0 copy has not run -> the pageable way, slot 0 untouched
    assert ring.full == 1 and p.stats["pf_ring_full"] == 1
    assert torch.equal(ring.rows[0], held0) and d[2].tolist() == rows[2].tolist()
    ring.ev[0].done = True                    # the copy of slot 0 ran
    VP._pf_upload(p, d[2], torch.full((16,), 7, dtype=torch.int32))
    assert ring.rows[0].tolist() == [7] * 16 and ring.full == 1


def test_mutant_v1_a_ring_that_overwrites_a_pending_slot_is_red(fake_cuda):
    class Overwriting(VP._PinRing):
        def take(self):
            with self.lock:
                i = self.next
                self.used[i] = True
                self.next = (i + 1) % len(self.ev)
                return i

    p = _cuda_peer()
    ring = p._pf_ring = Overwriting(16, slots=1)
    VP._pf_upload(p, torch.zeros(16, dtype=torch.int32), torch.full((16,), 1, dtype=torch.int32))
    held = ring.rows[0].clone()
    VP._pf_upload(p, torch.zeros(16, dtype=torch.int32), torch.full((16,), 2, dtype=torch.int32))
    with pytest.raises(AssertionError):
        assert torch.equal(ring.rows[0], held), "the pending slot was overwritten"


def test_v1_no_card_copies_plainly():
    p = types.SimpleNamespace(dev=torch.device("cpu"))
    dst = torch.zeros(4, dtype=torch.int32)
    VP._pf_upload(p, dst, torch.tensor([1, 2, 3, 4], dtype=torch.int32))
    assert dst.tolist() == [1, 2, 3, 4] and "_pf_ring" not in p.__dict__


def test_v1_the_ring_is_allocated_with_the_prefill_view_before_serving(fake_cuda, monkeypatch):
    lib = types.SimpleNamespace(g2l=torch.full((2, 16), -1, dtype=torch.int32), li={0: 0, 1: 1}, experts={0: [], 1: []})
    p = types.SimpleNamespace(dev=types.SimpleNamespace(type="cuda"), lib=lib, pf_tiers=(3,), g2l_pf=None, ing=None, tier_of=np.full((2, 16), 2, np.int64), tier=2, stats={})
    p._pf_row = lambda L: VP.V100Peer._pf_row(p, L)
    VP.V100Peer._sync_g2l_pf(p, [0])
    assert isinstance(p.__dict__.get("_pf_ring"), VP._PinRing) and p.g2l_pf is not None


# ------------------------------------------------------------------------------------------------------------------------------------------------ V2
def _eager_peer(pf=False, stream_id=5):
    lib = types.SimpleNamespace(g2l=torch.full((1, 16), -1, dtype=torch.int32), li={0: 0}, experts={0: []})
    lib.partial = lambda layer, h, ids, w: "out"
    return types.SimpleNamespace(dev=types.SimpleNamespace(type="cuda"), lib=lib, pf_tiers=(3,) if pf else (), g2l_pf=torch.full_like(lib.g2l, -1) if pf else None,
                                 g2l_pass=None, ing=None, tier_of=np.full((1, 16), 2, np.int64), tier=2, stats={})


def test_v2_every_expert_pass_records_an_event_on_its_stream(fake_cuda, monkeypatch):
    p = _eager_peer()
    cur = {"id": 5}
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: types.SimpleNamespace(cuda_stream=cur["id"]))
    assert VP.V100Peer._partial(p, 0, None, None, None, False) == "out"
    evs = VP._eager_events(p)
    assert len(evs) == 1 and evs[0].recorded == 1 and evs[0].stream.cuda_stream == 5
    cur["id"] = 9                                                       # the pass on ANOTHER thread's stream
    VP.V100Peer._partial(p, 0, None, None, None, False)
    VP.V100Peer._partial(p, 0, None, None, None, False)
    evs = VP._eager_events(p)
    assert len(evs) == 2 and sorted(e.stream.cuda_stream for e in evs) == [5, 9] and sum(e.recorded for e in evs) == 3, "one event per stream, re-recorded"


def test_v2_the_event_is_recorded_when_the_pass_raises_too(fake_cuda):
    p = _eager_peer()

    def boom(*a):
        raise RuntimeError("kernel launch failed")

    p.lib.partial = boom
    with pytest.raises(RuntimeError):
        VP.V100Peer._partial(p, 0, None, None, None, False)
    assert len(VP._eager_events(p)) == 1


def test_v2_the_events_join_the_release_fence_with_and_without_a_mirror_view(fake_cuda):
    p = _eager_peer(pf=False)
    assert VP.V100Peer._pf_sync_before_unclaim(p, 0, None) == [], "no pass yet: nothing to wait for"
    VP.V100Peer._partial(p, 0, None, None, None, False)
    got = VP.V100Peer._pf_sync_before_unclaim(p, 0, None)
    assert got == VP._eager_events(p) and len(got) == 1, "a seat WITHOUT a mirror view fences on the eager pass too"
    q = _eager_peer(pf=True)
    q.stream = types.SimpleNamespace(cuda_stream=1)
    q._sync_g2l_pf = lambda layers: None
    VP.V100Peer._partial(q, 0, None, None, None, False)
    got = VP.V100Peer._pf_sync_before_unclaim(q, 0, q.stream)
    assert len(got) == 2 and got[1] is VP._eager_events(q)[0], "the round stream's event first, then the eager pass's"


def test_v2_the_arena_waits_for_the_returned_events():
    """The arena side: ``before_unclaim`` events join ``_unclaim``'s fence (review A2) -- the eager pass's event is waited for like the round stream's."""
    waited = []

    class Ev:
        def __init__(self, n):
            self.n = n

        def synchronize(self):
            waited.append(self.n)

    ing = A.V100Ingest.__new__(A.V100Ingest)
    ing.state = {0: np.array([A.FREE])}
    ing.owner = {0: np.array([-1])}
    ing.x = types.SimpleNamespace(release_slot=lambda L, s: waited.append("released"))
    ing.before_unclaim = lambda L, st: [Ev("eager-5")]
    extra = ing._before_unclaim(0, None)
    ing._unclaim(0, 0, [Ev("round")] + extra)
    assert waited == ["round", "eager-5", "released"], "both events complete before the slot's memory goes"


def test_mutant_v2_a_partial_without_its_event_is_red(fake_cuda):
    src = open(VP.__file__).read()
    old = "            finally:\n                _note_eager_pass(self)\n"
    assert src.count(old) == 1
    ns = dict(VP.__dict__)
    exec(compile(src[src.index("    def _partial(self"):src.index("    def _partial_locked(self")].replace(old, "            finally:\n                pass\n")
                 .replace("    def _partial(", "def _partial(", 1).replace("\n    ", "\n"), VP.__file__, "exec"), ns)
    p = _eager_peer()
    ns["_partial"](p, 0, None, None, None, False)
    with pytest.raises(AssertionError):
        assert len(VP._eager_events(p)) == 1, "no event was recorded behind the pass"
