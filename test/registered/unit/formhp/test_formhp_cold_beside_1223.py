# SPDX-License-Identifier: Apache-2.0
"""qwen-1223 (FORMHP-COLD-BESIDE): the experts a wide prefill pass streams from host RAM are computed in the card's own tier call, as a second block of weights.

Device, start 12b (73bcc007f2, 23.12.2026), passes of 13 000 - 16 000 rows: seven calls of their own a layer cost the 5090 62 - 130 ms a pass and its host thread 53 - 75, for a tenth of the pairs.

  * the kernel's own text on the host (the harness of test_formhp_qwen_pfexperts_1223): experts of two arenas in one call, digit for digit the call over one; planted faults;
  * the driver: the start's test and race, a call that cannot, a kernel that raises;
  * the tier call of any format: in one where a kernel takes two blocks, else the two calls and their sum;
  * the cold stream: its block instead of its partial, the same sum; the block is read only when its copies have landed (counter-test: without the wait it is not the same), a group of the ring is given
    back behind its last reader; layers that do not come as one block are computed as before;
  * the window: the whole MoE window with the block in the tier's own call, digit for digit the one with calls of their own; a failure behind it costs the copies made ahead, no window."""
from __future__ import annotations

import contextlib
import ctypes
import os
import re
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from test_formhp_qwen_pfexperts_1223 import SRC, Problem, build, err, loud, marlin_of, px  # noqa: E402, F401 -- build and px are fixtures

from flliper.srt.layers.moe import formhp_cold_stream as cs_mod  # noqa: E402
from flliper.srt.layers.moe import formhp_marlin_grouped as mg  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=120, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

FIELDS = ("w13", "s13", "gs13", "w2", "s2", "gs2")


def part(arena, places):
    """A block of its own memory with ``places`` of ``arena``, in that order."""
    import dataclasses

    at = torch.tensor(places, dtype=torch.int64)
    return dataclasses.replace(arena, **{f: getattr(arena, f)[at].clone().contiguous() for f in (*FIELDS, "gs13_f32", "gs2_f32") if getattr(arena, f, None) is not None})


class Two:
    """A problem's experts dealt to two arenas: ``own`` in the tier's (behind them places of other experts), ``cold`` in the block. Both have foreign experts in memory behind their places as well, so a
    wrong address is a wrong number and no crash."""

    def __init__(self, p, own, cold, spare=2):
        self.p, self.first, others = p, len(own) + spare, [e for e in range(p.e)]
        self.wide_a, self.wide_b = part(p.arena, own + [others[(3 * i + 1) % p.e] for i in range(spare + len(cold))]), part(p.arena, cold + [others[(5 * i + 2) % p.e] for i in range(self.first)])
        self.a, self.b = part_view(self.wide_a, self.first), part_view(self.wide_b, len(cold))
        place = {**{e: i for i, e in enumerate(own)}, **{e: self.first + i for i, e in enumerate(cold)}, -1: -1}
        self.ids = torch.tensor([[place[int(e)] for e in r] for r in p.ids], dtype=torch.int32)

    def run(self, lib, blocks=3, wide=True, fill=0xEE):
        p, n, e = self.p, self.p.rows * self.p.topk, self.first + int(self.b.w13.shape[0])
        table = np.full(lib.table_size(p.rows, p.topk, e) + 32, fill, dtype=np.uint8)
        off = -table.ctypes.data % 16
        h, y = torch.full((n, p.I), 77.0, dtype=torch.bfloat16), torch.full((n, p.K), 77.0, dtype=torch.bfloat16)
        out, counts = torch.full((p.rows, p.K), 55.0, dtype=torch.float32 if wide else torch.bfloat16), (ctypes.c_long * 3)()
        at = lambda z: (ctypes.c_void_p * 6)(*[getattr(z, f).data_ptr() for f in FIELDS])  # noqa: E731
        lib.run2(self.ids.data_ptr(), p.x.data_ptr(), p.K, p.rows, p.topk, e, p.K, p.I, at(self.a), at(self.b), self.first, p.weight.data_ptr(), blocks, table.ctypes.data + off, h.data_ptr(),
                 y.data_ptr(), out.data_ptr(), p.K, int(wide), counts)
        assert int(table[off + lib.table_size(p.rows, p.topk, e)]) == fill, "written past the tables"
        return out, list(counts)


def part_view(block, places):
    import dataclasses

    return dataclasses.replace(block, **{f: getattr(block, f)[:places] for f in (*FIELDS, "gs13_f32", "gs2_f32") if getattr(block, f, None) is not None})


# ------------------------------------------------------------------------------------------------------------------------------------------------- the kernel
@pytest.mark.parametrize("own,cold", [([0, 2, 4, 6], [5, 1, 3]), ([4], [6, 5, 3, 2, 1, 0]), ([0, 1, 2, 3, 4, 6], [5])])
def test_experts_of_two_arenas_in_one_call(build, own, cold):  # noqa: F811
    """Whole tiles and tails on both sides; the pairs' arithmetic does not know where an expert lies, so the sums are those of one arena."""
    lib, p = build(), loud()
    one, at_once = p.run(lib)
    two, beside = Two(p, own, cold).run(lib)
    assert torch.equal(one, two) and at_once[1:] == beside[1:]                                 # the same products and tiles
    narrow, _ = Two(p, own, cold).run(lib, blocks=1, wide=False)
    assert torch.equal(narrow, one.to(torch.bfloat16))


MUTANTS = {
    "the block's places counted from the arena's": ("const int place = other ? now.tile.expert - two.first : now.tile.expert;", "const int place = now.tile.expert;"),
    "its weights taken from the arena": ("const uint32_t* const we = (other ? two.w : w) + place * w_words;", "const uint32_t* const we = w + place * w_words;"),
    "its scales taken from the arena": ("const uint8_t* const se = (other ? two.sc : sc) + place * s_bytes;", "const uint8_t* const se = sc + place * s_bytes;"),
    "its global scale taken from the arena": ("two.gs[a.tile.expert - two.first] : gs[a.tile.expert]", "gs[a.tile.expert - two.first] : gs[a.tile.expert]"),
    "one place too late": ("const bool other = TWO && now.tile.expert >= two.first;", "const bool other = TWO && now.tile.expert > two.first;"),
}


@pytest.mark.parametrize("what", list(MUTANTS))
def test_a_planted_fault_of_the_second_arena_is_caught(build, what):  # noqa: F811
    old, new = MUTANTS[what]
    assert SRC.count(old) == 1, what
    p = loud()
    lib = build(SRC.replace(old, new), "t%d" % list(MUTANTS).index(what))
    assert torch.equal(p.run(lib)[0], p.run(build())[0]), "one arena: not touched by it"
    got, _ = Two(p, [0, 2, 4, 6], [5, 1, 3]).run(lib)
    want, _ = p.run(build())
    assert not torch.allclose(got, want, rtol=1e-2, atol=0.0), what


# ------------------------------------------------------------------------------------------------------------------------------------------------- the driver
@pytest.fixture
def two(px, monkeypatch, build):  # noqa: F811
    """formhp_pfexperts over the kernels on the host, the call over two arenas as well."""
    PX, run = px
    lib = build()

    def run_beside(x, arena, block, ids, weight, table, h, y, out):
        rows, topk, k, i = int(x.shape[0]), int(ids.shape[1]), int(x.shape[1]), int(arena.w2.shape[1]) * 16
        first, e = int(arena.w13.shape[0]), int(arena.w13.shape[0]) + int(block.w13.shape[0])
        assert table.numel() >= PX.K.table_bytes(rows, topk, e) and ids.is_contiguous() and weight.dtype == torch.float32
        tab, counts = np.zeros(table.numel() + 16, dtype=np.uint8), (ctypes.c_long * 3)()
        at = lambda z: (ctypes.c_void_p * 6)(*[getattr(z, f).data_ptr() for f in FIELDS])  # noqa: E731
        lib.run2(ids.data_ptr(), x.data_ptr(), k, rows, topk, e, k, i, at(arena), at(block), first, weight.data_ptr(), 4, tab.ctypes.data + (-tab.ctypes.data % 16), h.data_ptr(), y.data_ptr(),
                 out.data_ptr(), k, int(out.dtype == torch.float32), counts)
        run_beside.calls.append((rows, first, e))

    run_beside.calls = []
    monkeypatch.setattr(PX.K, "run_beside", run_beside)
    monkeypatch.delenv(PX.ENV_TWO, raising=False)
    monkeypatch.setattr(mg, "PROMPT_ROWS", 64)
    PX.PromptState.ok = True
    return PX, run_beside


def _boot(PX, monkeypatch, us=(900.0, 700.0), **kw):
    from flliper.srt.layers import formhp_card_timer as T

    monkeypatch.setattr(T, "TorchCard", lambda device: None)
    ran = []

    def sustained(ways, card, **k):
        for w in ways:
            w()
            ran.append(1)
        return list(us)

    monkeypatch.setattr(T, "sustained_us", sustained)
    p = Problem([4] * 24, rows=48)
    ok = PX.boot_beside(part(p.arena, list(range(12))), list(range(12)), part(p.arena, list(range(12, 24))), list(range(12)), **{**dict(topk=4, share=0.3, max_rows=600, device="cpu"), **kw})
    return ok, ran


def test_the_start_tests_and_races_the_one_call(two, monkeypatch, caplog):
    PX, run2 = two
    caplog.set_level("INFO")
    ok, ran = _boot(PX, monkeypatch)
    assert ok is True and ran == [1, 1] and PX.PromptState.two_us == (900.0, 700.0)
    fig = re.search(r"FORMHP-COLD-BESIDE self-test PASSED \(rows=600 own pairs=(\d+) streamed=(\d+) tol_use=([\d.]+) \(in two calls ([\d.]+)\)", caplog.text)
    assert fig and int(fig[1]) > 300 and int(fig[2]) > 100, caplog.text[-900:]
    assert "without a pause: in calls of their own 0.900 ms, in one 0.700 -> IN ONE" in caplog.text
    assert PX.takes_beside(600) and mg.takes_beside(600) and not mg.takes_beside(63)
    monkeypatch.setenv(PX.ENV_TWO, "0")
    assert not PX.takes_beside(600)
    monkeypatch.setenv(PX.ENV_TWO, "auto")
    monkeypatch.setenv(PX.ENV, "0")                                                               # the kernel itself off: Marlin has no second block
    assert not PX.takes_beside(600)


@pytest.mark.parametrize("us", [(700.0, 900.0), (700.0, 700.0), (None, 700.0), (700.0, None)])
def test_only_the_winner_without_a_pause_is_taken(two, monkeypatch, us):
    PX, _run2 = two
    assert _boot(PX, monkeypatch, us=us)[0] is True and not PX.takes_beside(600)
    monkeypatch.setenv(PX.ENV_TWO, "1")
    assert PX.takes_beside(600)


def test_a_call_that_mixes_the_arenas_up_does_not_pass(two, monkeypatch, caplog):
    PX, run2 = two
    monkeypatch.setattr(PX.K, "run_beside", lambda x, arena, block, *a: run2(x, arena, part(block, [1, 0, *range(2, int(block.w13.shape[0]))]), *a))
    assert _boot(PX, monkeypatch)[0] is False and "self-test FAILED -> the streamed experts in calls of their own" in caplog.text and not PX.takes_beside(600)


@pytest.mark.parametrize("why", ["switched off", "kernel off", "shape", "places", "raises"])
def test_a_start_that_cannot(two, monkeypatch, caplog, why):
    PX, _run2 = two
    kw = {}
    if why == "switched off":
        monkeypatch.setenv(PX.ENV_TWO, "0")
    elif why == "kernel off":
        PX.PromptState.ok = False
    elif why == "shape":
        monkeypatch.setattr(PX.K, "unfit_beside", lambda a, b: "experts of another shape beside")
    elif why == "places":
        big = types.SimpleNamespace(**{f: torch.empty((1020, 16, 512), dtype=torch.int32) if f in ("w13", "w2") else torch.empty((1020, 16, 256), dtype=torch.uint8) for f in FIELDS})
        assert "1020 to" not in str(PX.K.unfit_beside(big, big)) and PX.K.unfit_beside(big, big) is not None
        monkeypatch.setattr(PX.K, "unfit_beside", lambda a, b: "1024 places in both (fewer than 1024)")
    else:
        def raises(*a):
            raise RuntimeError("no compiler")
        monkeypatch.setattr(PX.K, "run_beside", raises)
    assert _boot(PX, monkeypatch, **kw)[0] is False and not PX.takes_beside(600) and "FORMHP-COLD-BESIDE" in caplog.text


def _as_arenas(p, own, cold):
    t = Two(p, own, cold)
    return t, t.ids, torch.where(t.ids >= 0, p.weight, torch.zeros(())).contiguous()


def test_the_tier_call_of_any_format(two, monkeypatch):
    """One call where the kernel may, two and their sum where it may not (another width, the race lost, another format): the same partial."""
    from flliper.srt import formhp_construct as fc

    PX, run2 = two
    old = []

    def chain(h, arena, ids, w, plan, *a):                                                       # Marlin's: any arena
        old.append(int(arena.w13.shape[0]))
        out, _mag = PX.K.reference(h, arena, ids, torch.where(ids >= 0, w, torch.zeros_like(w)))
        return out.to(h.dtype)

    monkeypatch.setattr(mg, "_old_chain", chain)
    monkeypatch.setattr(PX, "MIN_ROWS", 64)
    p = Problem([70, 9, 17, 1, 128, 48, 33], rows=140)
    t, ids, w = _as_arenas(p, [0, 2, 4, 6], [5, 1, 3])
    experts = fc.MarlinTierExperts(fc.MarlinArenas({0: t.a}))
    want = p.want()[0]
    assert experts.places(0) == t.first == 6
    PX.PromptState.ok, PX.PromptState.two, PX.PromptState.two_us = True, True, (900.0, 700.0)
    assert experts.takes_beside(140)
    one = experts.beside(0, p.x, ids, w, t.b)
    assert one.dtype == torch.float32 and run2.calls == [(140, 6, 9)] and old == [] and err(one, p)[1] < 1.1 * err(p.want(rounded=True)[0].float(), p)[1]
    monkeypatch.setenv(PX.ENV_TWO, "0")
    assert not experts.takes_beside(140)
    apart = experts.beside(0, p.x, ids, w, t.b)                                                   # the prompt's kernel twice
    assert len(run2.calls) == 1 and old == [] and torch.allclose(apart, one, rtol=1e-5, atol=1e-3 * float(want.abs().max()))
    PX.PromptState.ok = False
    marlin = experts.beside(0, p.x, ids, w, t.b)                                                  # Marlin twice
    assert old == [6, 3] and torch.allclose(marlin.double(), want, rtol=2e-2, atol=1e-2 * float(want.abs().max()))
    extra = torch.randn(140, p.K)
    out = mg.marlin_masked_moe(p.x, t.a, ids, w, out_fp32=True, add=lambda: extra, beside=mg.Beside(t.b, 6))
    assert torch.allclose(out, marlin + extra, atol=1e-3 * float(want.abs().max()))
    asked = []                                                                                    # a thunk that has nothing to add (the window's tail adds the shared expert) is asked all the same
    assert torch.equal(mg.marlin_masked_moe(p.x, t.a, ids, w, out_fp32=True, add=lambda: asked.append(1), beside=mg.Beside(t.b, 6)), marlin) and asked == [1]
    assert mg.marlin_masked_moe(p.x, t.a, ids, w, beside=mg.Beside(t.b, 6)).dtype == p.x.dtype
    with pytest.raises(mg.MarlinCallError):
        mg.marlin_masked_moe(p.x, t.a, ids, w, add=extra, beside=mg.Beside(t.b, 6))


def test_a_kernel_that_raises_over_two_arenas_keeps_the_one_for_one(two, monkeypatch, caplog):
    PX, _run2 = two
    p = Problem([70, 9, 17, 1, 128, 48, 33], rows=140)
    t, ids, w = _as_arenas(p, [0, 2, 4, 6], [5, 1, 3])
    PX.PromptState.two, PX.PromptState.two_us = True, (900.0, 700.0)

    def raises(*a):
        raise RuntimeError("table is too small")

    monkeypatch.setattr(PX.K, "run_beside", raises)
    ask = lambda **k: PX.maybe(p.x, t.a, ids, w, out_fp32=True, add=None, scaling=None, inplace=False, **k)  # noqa: E731
    assert ask(beside=mg.Beside(t.b, 6)) is None and PX.PromptState.two is False and PX.PromptState.ok is True and "in calls of their own from here on" in caplog.text
    own = torch.where(ids < 6, ids, torch.full_like(ids, -1))
    alone = PX.maybe(p.x, t.a, own, w, out_fp32=True, add=None, scaling=None, inplace=False)
    asked = []
    assert torch.equal(PX.maybe(p.x, t.a, own, w, out_fp32=True, add=lambda: asked.append(1), scaling=None, inplace=False), alone) and asked == [1]
    PX.PromptState.two = True
    assert ask(beside=mg.Beside(t.b, 5)) is None                                                  # another beginning than the arena's end: not this kernel's


def test_the_construction_looks_at_the_second_layer(two, monkeypatch):
    from flliper.srt import formhp_construct as fc

    PX, _run2 = two
    seen = {}
    monkeypatch.setattr(PX, "boot", lambda arena, slots, **k: seen.update(one=(int(arena.w13.shape[0]), list(slots))) or True)
    monkeypatch.setattr(PX, "boot_beside", lambda arena, slots, block, cold, **k: seen.update(two=(int(arena.w13.shape[0]), list(slots), int(block.w13.shape[0]), list(cold), torch.equal(block.w13, p.arena.w13[:64]))))
    p = Problem([1] * 70, rows=70)
    q = part(p.arena, list(range(8)))
    experts = fc.MarlinTierExperts(fc.MarlinArenas({3: q, 7: p.arena, 9: q}))
    assert PX.at_construction(experts, topk=4, share=0.3, max_rows=2048) is True and "two" not in seen
    assert PX.at_construction(experts, topk=4, share=0.3, max_rows=2048, streams=True) is True
    assert seen == {"one": (8, list(range(8))), "two": (8, list(range(8)), 64, list(range(64)), True)}


# ----------------------------------------------------------------------------------------------------------------------------------------- the cold stream
import test_formhp_coldgroupnvfp4_pkgG as pg  # noqa: E402 -- the grouped stream of a format with scales (the Qwen's), rows and values of its own


def _compute(got, h, w, sub=8):
    """What the tier's own calls make of the block: sub-chunk by sub-chunk."""
    return torch.cat([pg.tier_fn(got.block, h[s:s + sub], got.slots[s:s + sub], w[s:s + sub]) for s in range(0, int(h.shape[0]), sub)])


def _close(a, b):
    return torch.allclose(a, b, rtol=1e-5, atol=2e-2)


def test_the_block_instead_of_the_partial():
    arenas, cs = pg._cs()
    _a, was = pg._cs()
    for layer in range(pg.LAYERS):
        h, slots, w = pg.window(10 + layer)
        was(layer, h, slots, w)
        got = cs(layer, h, slots, w, as_block=True)
        assert isinstance(got, cs_mod.ColdBlock) and got.n == pg.E and got.slots.dtype == torch.int32 and bool(((got.slots >= 0) == (slots >= 0)).all())
        assert _close(_compute(got, h, w), pg.reference(arenas[layer], h, slots, w))
        got.done()
        assert got.block is None
        got.done()                                                                                # once is enough
    theirs = {k: v for k, v in cs.stats.items() if k != "beside"}
    assert theirs == dict(was.stats) and cs.stats["beside"] == pg.LAYERS and cs.stats["prefetch_hits"] > 0      # the same copies, ahead as before
    assert re.search(r" beside=4 ", cs.issue_line(0))


@pytest.mark.parametrize("why", ["ring too small", "no grouped call"])
def test_a_layer_that_is_no_block_is_computed_as_before(why):
    arenas, cs = pg._cs(ring_slots=4) if why == "ring too small" else pg._cs(grouped=False)
    for layer in range(pg.LAYERS):
        h, slots, w = pg.window(10 + layer)
        got = cs(layer, h, slots, w, as_block=True)
        assert isinstance(got, torch.Tensor) and got.dtype == torch.float32 and _close(got, pg.reference(arenas[layer], h, slots, w))
    assert "beside" not in cs.stats
    empty = cs(0, torch.zeros(0, pg.H), torch.zeros((0, pg.K), dtype=torch.int32), torch.zeros(0, pg.K), as_block=True)
    assert tuple(empty.shape) == (0, pg.H)


def test_records_of_the_form_ring_come_as_a_block_and_else_as_before(monkeypatch):
    """The other models' way (FORMHP-COLDSTREAM's form ring: a layer's records already in the arena's form)."""
    monkeypatch.setattr(cs_mod, "form_stream_on", lambda: True)
    arenas, cs = pg._cs()
    cs.form_store = object()
    there = [True]

    def grouped(layer, waves, W, cur):
        rows = [r for wv in waves for r in wv]
        pad = [r for j, wv in enumerate(waves) for r in (list(wv) + [wv[0]] * (W - len(wv)) if j + 1 < len(waves) else list(wv))]
        assert pad == rows
        z = [arenas[layer][r] for r in rows]
        return (torch.stack([r.gu for r in z]), torch.stack([r.down for r in z]), torch.tensor([r.sg for r in z]), torch.tensor([r.sd for r in z])) if there[0] else None

    monkeypatch.setattr(cs, "_form_grouped", grouped)
    monkeypatch.setattr(cs, "_form_book", lambda mb, n, t0, t1: cs.stats.__setitem__("experts", cs.stats["experts"] + n))
    h, slots, w = pg.window(10)
    got = cs(0, h, slots, w, as_block=True)
    assert isinstance(got, cs_mod.ColdBlock) and _close(_compute(got, h, w), pg.reference(arenas[0], h, slots, w)) and cs.stats["grouped_calls"] == 0
    got.done()
    there[0] = False                                                                              # a record is missing: the layer goes the ggml way, whole
    h, slots, w = pg.window(11)
    got = cs(1, h, slots, w, as_block=True)
    assert _close(got if isinstance(got, torch.Tensor) else _compute(got, h, w), pg.reference(arenas[1], h, slots, w))


class _Copy:
    """A copy on its way: what it brings is there when somebody has waited for it, not before."""

    def __init__(self, land):
        self.land_, self.here = land, False

    def land(self):
        if not self.here:
            self.here = True
            self.land_()

    def query(self):
        return self.here


class _Stream:
    def __init__(self, trace, deaf=False):
        self.trace, self.deaf = trace, deaf

    def wait_event(self, ev):
        self.trace.append(("wait", ev))
        if isinstance(ev, _Copy) and not self.deaf:
            ev.land()

    def wait_stream(self, other):
        self.trace.append(("wait_stream", None))


class _Event:
    trace = None

    def record(self, stream=None):
        _Event.trace.append(("record", self))

    def query(self):
        return True


def _card(monkeypatch, cs, deaf=False):
    """The stream on a card: a wave's copies land when the compute stream has waited for them; until then its group of the ring holds what no expert has."""
    trace = _Event.trace = []
    compute = _Stream(trace, deaf)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: compute)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(cs_mod, "_plan_handoff_mark", lambda cuda, device: None)
    monkeypatch.setattr(cs_mod, "_plan_handoff_take", lambda mark, tensors, cuda, device: None)
    real = cs._copy_wave

    def copy_wave(experts, wave, buf, consumed, stream=None, picked=None):
        trace.append(("copy", id(buf[0]), consumed))
        for t in buf:
            t.fill_(0xAB)
        cs.cuda = False
        try:
            return _Copy(lambda: _land(cs, real, experts, wave, buf, picked, trace))
        finally:
            cs.cuda = True

    convert = cs.convert

    def converted(*a, **k):
        trace.append(("convert", None))
        return convert(*a, **k)

    monkeypatch.setattr(cs, "_copy_wave", copy_wave)
    cs.convert = converted
    cs.cuda, cs._copy_stream = True, _Stream(trace)
    monkeypatch.setattr(cs, "_to_device", lambda t: t)
    return trace


def _land(cs, real, experts, wave, buf, picked, trace):
    trace.append(("land", id(buf[0])))
    cs.cuda = False
    try:
        real(experts, wave, buf, None, stream=None, picked=picked)
    finally:
        cs.cuda = True


def _pass(cs, arenas, as_block=True):
    out = []
    for layer in range(pg.LAYERS):
        h, slots, w = pg.window(10 + layer)
        got = cs(layer, h, slots, w, as_block=as_block)
        if isinstance(got, cs_mod.ColdBlock):
            _Event.trace.append(("tier", None))
            part_, block = _compute(got, h, w), got
            block.done()
            got = part_
        out.append((got, pg.reference(arenas[layer], h, slots, w)))
    return out


def test_a_place_is_read_only_when_its_copy_has_landed(monkeypatch):
    arenas, cs = pg._cs()
    trace = _card(monkeypatch, cs)
    assert all(_close(a, b) for a, b in _pass(cs, arenas))
    # a group of the ring is given back behind its last reader (the gather in front of the convert), and its next copy waits for exactly that
    given, last = {}, None
    for i, e in enumerate(trace):
        if e[0] == "convert":
            last = i
        elif e[0] == "record":
            given[id(e[1])] = (i, last)
        elif e[0] == "copy" and e[2] is not None:
            at, behind = given[id(e[2])]
            assert behind is not None and behind < at < i
    assert sum(e[0] == "copy" and e[2] is not None for e in trace) > 0 and cs.stats["beside"] == pg.LAYERS


def test_counter_test_without_the_wait_the_places_hold_something_else(monkeypatch):
    arenas, cs = pg._cs()
    _card(monkeypatch, cs, deaf=True)
    assert not any(_close(a, b) for a, b in _pass(cs, arenas))


def test_a_ring_that_is_the_block_is_given_back_behind_the_tiers_calls(monkeypatch):
    """A format whose ring rows ARE the arena's (no scales, no convert of its own memory): the tier's calls are the last readers."""
    def same(w13, w2, a, b):
        return (w13, w2, torch.zeros(int(w13.shape[0])), torch.zeros(int(w13.shape[0])))

    same.grouped = True
    arenas, cs = pg._cs(convert=same)
    for rows in arenas.values():
        for r in rows:
            r.sg, r.sd = 0.0, 0.0
    assert cs.grouped and not cs.grouped_scales
    trace = _card(monkeypatch, cs)
    assert all(_close(a, b) for a, b in _pass(cs, arenas))
    given = {id(e[1]): i for i, e in enumerate(trace) if e[0] == "record"}
    waited = [given[id(e[2])] for e in trace if e[0] == "copy" and e[2] is not None]
    assert waited
    for at in waited:                                                                             # what the next copy into a group waits for stands behind the tier's calls of the layer it held
        behind = [e[0] for e in trace[:at] if e[0] in ("convert", "tier")]
        assert behind[-1] == "tier"


def _streams(monkeypatch, cs):
    """:func:`_card` with a current stream, and every table's way onto the card with the stream it was queued on."""
    trace = _card(monkeypatch, cs)
    now = [torch.cuda.current_stream()]
    compute, copy_ = now[0], cs._copy_stream

    @contextlib.contextmanager
    def stream(s):
        now.append(s)
        try:
            yield
        finally:
            now.pop()

    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: now[-1])
    monkeypatch.setattr(cs, "_to_device", lambda t: (trace.append(("table", "compute" if now[-1] is compute else "copy" if now[-1] is copy_ else "?")), t)[1])
    return trace


@pytest.mark.parametrize("as_block", [True, False])
@pytest.mark.parametrize("first", ["1", "0"])
def test_the_next_layers_table_goes_in_front_of_its_experts(monkeypatch, first, as_block):
    """Start 14: 4 KB behind 28 experts, on the stream that computes: 1.4 to 4.4 ms a layer. In front of them, on the stream that copies, nobody waits for it."""
    from flliper.srt import formhp_pf2b_switches as sw

    assert "FLLIPER_FORMHP_COLD_PLAN_FIRST" in sw.NAMES
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_PLAN_FIRST", first)
    arenas, cs = pg._cs()
    trace = _streams(monkeypatch, cs)
    assert all(_close(a, b) for a, b in _pass(cs, arenas, as_block))
    tables = [i for i, e in enumerate(trace) if e[0] == "table"]
    on = [trace[i][1] for i in tables]
    assert on[0] == "compute" and cs.stats["plans_ahead"] >= pg.LAYERS - 1 and cs.stats["plans_cached"] == pg.LAYERS - 1      # the first layer plans at its call
    if first == "1":
        assert on[1:] == ["copy"] * (pg.LAYERS - 1) and cs.stats["plans_ahead"] == pg.LAYERS - 1                    # once a layer, however often the walk meets it
        copies = [i for i, e in enumerate(trace) if e[0] == "copy"]
        waves = -(-pg.E // pg.WAVE)
        for layer in range(1, pg.LAYERS):
            assert tables[layer] < copies[layer * waves], "behind the first copy of its layer"
    else:
        assert set(on) == {"compute"}


# ------------------------------------------------------------------------------------------------------------------------------------------------- the window
import formhp_wp11_kit as kit  # noqa: E402
import test_formhp_pfovl_1026 as ovl  # noqa: E402
import test_formhp_qwen_relief_wavefront_1223 as q9  # noqa: E402
from test_formhp_qwen_relief_wavefront_1223 import rigs  # noqa: E402, F401 -- a fixture

from flliper.srt import formhp_worker_forward as fw  # noqa: E402


class _Tier(fw.ReferenceTierExperts):
    """The host tier's reference experts, with the second block a call can take in (formhp_construct.MarlinTierExperts' three words)."""

    def __init__(self, rig, on=True):
        super().__init__(rig.arenas[fw.TIER_HOST].apply)
        self.on, self.alone, self.both, self.asked = on, 0, [], []

    def takes_beside(self, rows):
        self.asked.append(int(rows))
        return self.on

    def places(self, layer):
        return kit.COUNTS[fw.TIER_HOST] + 2

    def __call__(self, layer, h, slots, w):
        self.alone += 1
        return super().__call__(layer, h, slots, w)

    def beside(self, layer, h, ids, w, block):
        first = self.places(layer)
        assert ids.dtype == torch.int32 and not bool(((ids >= first - 2) & (ids < first)).any()), "a place of the arena that holds no expert"
        self.both.append((layer, int(h.shape[0]), int((ids >= first).sum())))
        return fw.reference_masked_partial(lambda la, s, x: self.apply(la, s, x) if s < first else block(la, s - first, x), layer, h, ids, w)


class _Cold(q9._Cold):
    """The cold stream of the rig, its experts as a block in an order of their own."""

    def __init__(self, rig, how="block"):
        super().__init__(rig)
        self.how, self.blocks, self.done_, self.ended = how, 0, 0, 0

    def end_round(self):
        self.ended += 1

    def __call__(self, layer, h, slots, w, rows=None, as_block=False):
        if as_block and self.how == "raises":
            raise RuntimeError("the ring did not fit")
        if not as_block or self.how == "partial":
            return super().__call__(layer, h, slots, w, rows)
        self.calls.append((layer, int((slots >= 0).sum()), None if rows is None else list(rows)))
        used = sorted({int(s) for s in slots[slots >= 0].tolist()}, reverse=True)
        place = {s: i for i, s in enumerate(used)}
        ids = torch.tensor([[place.get(int(s), -1) for s in r] for r in slots], dtype=torch.int32).view(slots.shape)
        self.blocks += 1

        def then():
            self.done_ += 1
            if self.how == "copies ahead fail":
                raise RuntimeError("CUDA error: invalid argument")

        return cs_mod.ColdBlock(lambda la, s, x: self.apply(la, used[s], x), ids, len(used), then)


def _host(r, how="block", on=True):
    r.host.host_experts, r.host.cold_stream = _Tier(r, on), _Cold(r, how)
    return r.host.host_experts, r.host.cold_stream


@pytest.mark.parametrize("T, cuts", [(21, [8]), (40, [16]), (61, [16, 32])])
def test_the_window_with_the_block_in_the_tiers_own_call(rigs, T, cuts):  # noqa: F811
    """No relief: every expert in host RAM is this card's. The same sum, digit for digit, no call of the tier alone and none for the streamed experts."""
    toy, x, want = q9._reference(rigs, T)
    r = rigs(relief=False)
    tier, cold = _host(r)
    assert torch.equal(ovl.sequential(r, toy, x, [0])[0], want)
    n = -(-T // 8)
    assert tier.alone == 0 and [b[:2] for b in tier.both] == [(la, min(8, T - 8 * k)) for la in range(kit.L) for k in range(n)] and sum(b[2] for b in tier.both) > 0
    assert cold.blocks == cold.done_ == kit.L and tier.asked == [8] * kit.L
    tier.both.clear()
    assert torch.equal(q9._wave(r, toy, x, cuts), want) and len(tier.both) == n * kit.L and tier.alone == 0 and not r.errors


def test_beside_the_relief_only_the_hosts_own_rows_come_as_a_block(rigs):  # noqa: F811
    """One record of the cold experts is missing with the partner cards: the host streams that one."""
    import test_formhp_pf_relief_1121 as rt

    T, cuts = 40, [16]
    toy, x, want = q9._reference(rigs, T)
    r = rigs(relief=False)
    _t, _s, rows = r.tmap.host_tables()
    cpu = {(la, e) for la in range(kit.L) for e in range(kit.E) if int(_t[la, e]) == fw.TIER_CPU}
    gone = {min(k for k in cpu if k[0] == la) for la in range(kit.L)}
    r = rigs(main=rt._Store(in_ring={(la, e) for la in range(kit.L) for e in range(kit.E)} - gone))
    tier, cold = _host(r)
    assert torch.equal(q9._wave(r, toy, x, cuts), want) and not r.errors
    assert cold.blocks == kit.L and tier.alone == 0 and all(c[2] is not None and len(c[2]) == 1 for c in cold.calls)


@pytest.mark.parametrize("how,on", [("block", False), ("partial", True), ("copies ahead fail", True), ("raises", True)])
def test_what_does_not_come_as_a_block_or_fails(rigs, how, on):  # noqa: F811
    T, cuts = 40, [16]
    toy, x, want = q9._reference(rigs, T)
    r = rigs(relief=False)
    tier, cold = _host(r, how, on)
    assert torch.equal(ovl.sequential(r, toy, x, [0])[0], want) and torch.equal(q9._wave(r, toy, x, cuts), want) and not r.errors
    n = 2 * kit.L * 5
    if how == "copies ahead fail":                                                               # behind the window's last reader: the copies made ahead are lost, no window
        assert (tier.alone, len(tier.both)) == (0, n) and r.host.cold_stream_fallbacks == 2 * kit.L <= cold.ended
    else:
        assert (tier.alone, len(tier.both), cold.blocks) == (n, 0, 0) and r.host.cold_stream_fallbacks == (2 * kit.L if how == "raises" else 0)


def test_tiers_without_the_word_are_asked_nothing(rigs):  # noqa: F811
    T = 40
    toy, x, want = q9._reference(rigs, T)
    r = rigs(relief=False)
    r.host.cold_stream = cold = _Cold(r)
    assert not hasattr(r.host.host_experts, "takes_beside") and torch.equal(ovl.sequential(r, toy, x, [0])[0], want) and cold.blocks == 0


def test_the_switch_is_live_and_the_host_card_alone_looks_at_it():
    import inspect

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt.environ import envs

    assert "FLLIPER_FORMHP_COLD_BESIDE" in sw.NAMES and envs.FLLIPER_FORMHP_COLD_BESIDE.get() == "auto"
    src = inspect.getsource(fc)
    assert src.count('streams=getattr(parts.host.runtime, "cold_stream", None) is not None)') == 1
