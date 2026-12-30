# SPDX-License-Identifier: Apache-2.0
"""formhp-creditwait-1109: a cold plan-ahead made on a PUT stream (the idle pump of a put's credit spin) is handed to the compute
stream in order -- the consumer waits for the producer's event AND keeps the plan's blocks out of the producer stream's pool until its
clone has read them.

Live (230v7x5, image 1b93365bb, ``boot_weg2_dkrnfnvfp4bbar1sw311090735_1b93365bb7_1109_073549.D.log``): READY;
 TP1 / TP2 raise ``FormhpPeerDeadline: credit wait on rank 0 ... partial slot 0`` -- a SYMPTOM: rank 0 hit a device assert in
eager prefill pass 292 (14742 rows) and the driver wrote ``gpucore.837`` (FORMHP-DEADLINE-DUMP gpu_core=WRITING). The core:
``at::native::_scatter_gather_elementwise_kernel<128, 8, _cuda_scatter_gather_internal_kernel<false, OpaqueType<8>, long>>`` grid
(144) x (128), params N = 147420 = 14742 x top-k 10, dims 1, strides out 8 / src 0 / index 8, ``index_size`` (c[0][0x5f0]) = 1,
loaded index 517 in every sampled lane outside the first-fault warp. torch 2.11 ``index_select_out_cuda_impl`` takes
``at::gather_out`` above 16 indices, so this is ``x.index_select(0, idx)`` of a ONE-element int64 table with T x k indices. In the
tree that is ``GpuStreamColdWave._grouped_layer``: ``base`` = the wave table ``[j * W]`` (n_w = 1 here, n_w = 3 in 230v6b gpucore.823
-- same kernel, index_size 3, index 517), indexed with ``pos.clamp(min=0) // W`` (W = 32). A valid ``pos`` is -1 or a position in
the call's rows (< n_w * W); 517 means pos ~ 16550 for (nearly) every lane = garbage ``pos_lut[0]`` (always -1 when made).

``pos_lut`` came from the plan-ahead cache (FORMHP-COLDISSUE plans_cached=44 of 48 layers per round). ``_note_ahead_plan -> _plan``
queues its pinned H2D + casts on the CURRENT stream and allocates the tensors from that stream's pool; the walk also runs from
``ex.idle -> pump`` inside ``_put_one``'s ``torch.cuda.stream(put stream)`` while a credit spin waits (put_credit_ms 137-268 per round
in 230v7x5). The consume cloned on the compute stream with no event and dropped the cached tensors at once -> their blocks went back
to the PUT stream's pool while the lagging compute stream had not read them; the put stream's next allocation reused and wrote them.

The stream model orders work only through events (``wait_event`` on a recorded position) and models the caching allocator's rule:
a block freed while another stream still has to read it is reusable by its own stream unless ``record_stream`` named the reader.
Red on the old consume (clone without hand-off) and on each mutant (no wait / no record_stream / mark before the plan); green on the
fix. CPU only, plain pytest, never -n.

qwen-1223 (FLLIPER_FORMHP_COLD_PLAN_FIRST): the walk makes every plan on the COPY stream, in front of its layer's experts -- the same hand-off, the same two hazards, the same mutants. The kernels of a layer
read the clone, made on their own stream; the plan's own blocks go back to the copy stream's pool behind it, so the next plan never lands in one that is still read.
"""

from __future__ import annotations

import contextlib
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

LAYER, N_ROWS, W = 5, 110, 32
ROWS = list(range(3, 3 + 30))          # 30 streamed rows <= W: n_w = 1, the 230v7x5 wave table [0]


class _St:
    """A CUDA stream double: ``tail`` = ops queued; ``deps`` = (stream, position) pairs this stream waited for."""

    def __init__(self, name):
        self.name, self.tail, self.deps = name, 0, []

    def enqueue(self):
        self.tail += 1
        return self.tail

    def wait_event(self, ev):
        self.deps.append((ev.st, ev.pos))

    def ordered_after(self, st, pos) -> bool:
        return (st is self and self.tail >= pos) or any(s is st and p >= pos for s, p in self.deps)


class _Ev:
    def __init__(self, *a, **k):
        self.st, self.pos = None, 0

    def record(self, st=None):
        self.st = st if st is not None else _current()
        self.pos = self.st.tail


COMP, PUT, COPY = _St("compute"), _St("put1"), _St("copy")
_CUR = {"st": None}
_RECORDED = {}     # id(tensor) -> streams named by record_stream
_MADE = {}         # id(tensor) -> (stream, position) of the H2D + cast that writes it


def _current(*_a, **_k):
    return _CUR["st"] if _CUR["st"] is not None else COMP


@contextlib.contextmanager
def _on(st):
    prev, _CUR["st"] = _CUR["st"], st
    try:
        yield
    finally:
        _CUR["st"] = prev


def _record_stream(self, st):
    _RECORDED.setdefault(id(self), []).append(st)


def _verdict(plan, consumer):
    """RACE reasons of a consume of ``plan`` (the cached (pos_lut, sg, sd)) on ``consumer`` -- empty = ordered."""
    bad = []
    for name, t in zip(("pos_lut", "sg", "sd"), plan):
        made = _MADE.get(id(t))
        assert made is not None, f"{name}: the model saw no producer write"
        if not consumer.ordered_after(*made):
            bad.append(f"{name}: read before the producer's H2D/cast on {made[0].name}")
        if made[0] is not consumer and consumer not in _RECORDED.get(id(t), []):
            bad.append(f"{name}: freed to {made[0].name}'s pool while {consumer.name} still reads it (no record_stream)")
    return bad


@pytest.fixture
def cs(monkeypatch):
    from flliper.srt.layers.moe import formhp_cold_stream as C

    COMP.__init__("compute")
    PUT.__init__("put1")
    COPY.__init__("copy")
    _CUR["st"] = None
    _RECORDED.clear()
    _MADE.clear()
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(torch.cuda, "current_stream", _current)
    monkeypatch.setattr(torch.cuda, "stream", _on)
    monkeypatch.setattr(torch.Tensor, "record_stream", _record_stream, raising=False)
    monkeypatch.setattr(C, "_plan_ahead_on", lambda: True)
    w = object.__new__(C.GpuStreamColdWave)
    w.cuda, w.device = True, torch.device("cpu")
    w.stats, w._ahead_plan, w._gs_checked, w._copy_stream = {}, {}, set(), COPY
    orig_plan = C.GpuStreamColdWave._plan

    def _to_device(t):              # the pinned H2D: queued on the CURRENT stream (CPU tensor stands in for the card copy)
        _current().enqueue()
        return t.clone()

    def _plan(self, layer, experts, rows, scales=None):
        out = orig_plan(self, layer, experts, rows, scales)
        st = _current()
        pos = st.enqueue()          # the casts of the blob slices (to int64 / float32), on the same stream
        for t in out:
            _MADE[id(t)] = (st, pos)
        return out

    w._to_device = _to_device
    monkeypatch.setattr(C.GpuStreamColdWave, "_plan", _plan)
    experts = [types.SimpleNamespace(sg=1.0 + r / 1024, su=1.0 + r / 1024, sd=2.0 + r / 512) for r in range(N_ROWS)]
    return C, w, experts


def _walk_on_put_stream(w, experts):
    """The 230v7x5 producer: ``_put_one`` -> ``torch.cuda.stream(put)`` -> credit ``_spin_flag`` -> ``ex.idle`` -> ``pump`` ->
    ``_prefetch_ahead`` -> ``_note_ahead_plan`` of a layer ahead."""
    with _on(PUT):
        PUT.enqueue()                            # the put stream's earlier request DMAs
        w._note_ahead_plan(LAYER, experts, ROWS)
    COMP.enqueue()                               # the compute stream lags (host tier, dense) -- nothing orders it after the put stream
    return w._ahead_plan[LAYER][2]


def _walk_in_front_of_the_copies(w, experts):
    """qwen-1223: ``_prefetch_ahead`` at a layer's end on the compute stream, or from a put's spin: the plan is queued on the copy stream, then the layer's experts."""
    with _on(PUT):
        w._note_ahead_plan(LAYER, experts, ROWS, first=True)
    at = COPY.tail
    COPY.enqueue()                               # the experts of the layer
    COMP.enqueue()
    cached = w._ahead_plan[LAYER][2]
    assert all(_MADE[id(t)][0] is COPY and _MADE[id(t)][1] <= at for t in cached) and PUT.tail == 0
    w._note_ahead_plan(LAYER, experts, ROWS, first=True)             # the walk meets the layer again: the plan it has stays, nothing is queued behind the experts
    assert w._ahead_plan[LAYER][2] is cached and COPY.tail == at + 1
    return cached


WALKS = {"put spin": _walk_on_put_stream, "in front of the copies": _walk_in_front_of_the_copies}


@pytest.mark.parametrize("walk", list(WALKS))
def test_plan_ahead_from_a_put_spin_reaches_the_compute_stream_in_order(cs, walk):
    C, w, experts = cs
    cached = WALKS[walk](w, experts)
    with _on(COMP):
        pos_lut, sg, sd = w._take_plan(LAYER, experts, ROWS, True)
    assert _verdict(cached, COMP) == []
    assert w.stats["plans_cached"] == 1
    ref = C.GpuStreamColdWave._plan(w, LAYER, experts, ROWS)       # bit-identical to the inline plan
    for a, b in zip((pos_lut, sg, sd), ref):
        assert torch.equal(a, b)
    assert int(pos_lut[0]) == -1 and int(pos_lut.max()) == len(ROWS) - 1   # what base.index_select(0, pos // W) may see: < n_w * W


@pytest.mark.parametrize("walk", list(WALKS))
def test_the_old_consume_races(cs, walk):
    """1b93365bb: ``pos_lut, sg, sd = cached[2]; clone()`` -- no hand-off. The model names both hazards."""
    C, w, experts = cs
    cached = WALKS[walk](w, experts)
    with _on(COMP):
        hit = w._ahead_plan.pop(LAYER)
        _ = [t.clone() for t in hit[2]]
    bad = _verdict(cached, COMP)
    assert any("read before" in b for b in bad) and any("no record_stream" in b for b in bad)


@pytest.mark.parametrize("walk", list(WALKS))
@pytest.mark.parametrize("mutant", ["no_wait", "no_record", "mark_before_plan"])
def test_mutants_are_red(cs, monkeypatch, mutant, walk):
    C, w, experts = cs
    if mutant == "no_wait":
        def take(mark, tensors, cuda, device):
            cur = torch.cuda.current_stream(device)
            for t in tensors:
                t.record_stream(cur)
        monkeypatch.setattr(C, "_plan_handoff_take", take)
    elif mutant == "no_record":
        def take(mark, tensors, cuda, device):
            torch.cuda.current_stream(device).wait_event(mark[1])
        monkeypatch.setattr(C, "_plan_handoff_take", take)
    else:
        early = {}
        orig_note = C.GpuStreamColdWave._note_ahead_plan

        def note(self, layer, experts_, rows, first=False):
            with (self._stream_ctx() if first else contextlib.nullcontext()):
                early.setdefault("mark", C._plan_handoff_mark(self.cuda, self.device))   # the event BEFORE the plan's H2D is queued
            orig_note(self, layer, experts_, rows, first=first)
            e = self._ahead_plan[int(layer)]
            self._ahead_plan[int(layer)] = (e[0], e[1], e[2], early["mark"])
        monkeypatch.setattr(C.GpuStreamColdWave, "_note_ahead_plan", note)
    cached = WALKS[walk](w, experts)
    with _on(COMP):
        w._take_plan(LAYER, experts, ROWS, True)
    assert _verdict(cached, COMP) != []


def test_a_plan_without_its_producer_mark_on_a_card_is_refused_by_name(cs):
    C, w, experts = cs
    _walk_on_put_stream(w, experts)
    e = w._ahead_plan[LAYER]
    w._ahead_plan[LAYER] = (e[0], e[1], e[2], None)
    with _on(COMP), pytest.raises(RuntimeError, match="producer mark"):
        w._take_plan(LAYER, experts, ROWS, True)


def test_off_a_card_no_streams(cs):
    C, w, experts = cs
    w.cuda = False
    w._note_ahead_plan(LAYER, experts, ROWS)
    assert w._ahead_plan[LAYER][3] is None
    pos_lut, _sg, _sd = w._take_plan(LAYER, experts, ROWS, True)
    assert int(pos_lut[0]) == -1 and _RECORDED == {}


def test_stale_plan_rebuilds_inline_on_the_calling_stream(cs):
    """A snapshot mismatch (a swap rewrote a row's scales) replans inline on the CURRENT stream -- same-stream, nothing to hand off."""
    C, w, experts = cs
    _walk_on_put_stream(w, experts)
    experts[ROWS[0]].sg = 9.0
    with _on(COMP):
        out = w._take_plan(LAYER, experts, ROWS, True)
    assert w.stats["plans_stale"] == 1
    assert all(_MADE[id(t)][0] is COMP for t in out)


def test_a_plan_made_on_the_consuming_stream_needs_no_hand_off(cs):
    """The walk of the call itself / the window end (compute stream): stream order is the order -- no wait, no record_stream
    (the ring protocol test on fake CUDA counts exactly the copy waits)."""
    C, w, experts = cs
    w._note_ahead_plan(LAYER, experts, ROWS)
    cached = w._ahead_plan[LAYER][2]
    deps0 = list(COMP.deps)
    with _on(COMP):
        w._take_plan(LAYER, experts, ROWS, True)
    assert COMP.deps == deps0 and _RECORDED == {}
    assert _verdict(cached, COMP) == []
