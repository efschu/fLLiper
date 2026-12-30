# SPDX-License-Identifier: Apache-2.0
"""formhp-pkgg-1027 (FLLIPER_FORMHP_HANDBACK_ASYNC): the chunk room's give-back FILL and the lend's moves leave the scheduler
thread -- and write the SAME bytes as before.

Evidence: py-spy formb125 TP0 (28.10., 40 s, 6 agents; /srv/flliper/tp0_125_pkgg.raw): set_transient = 213 of 1051 scheduler
thread samples (20.3 %) -- the give-back's fill 126 (cpu_to_marlin_stacked / convert_block + one store.write -> block_write per
expert + a host .tolist() per batch, between two device syncs, up to FILL_HANDBACK_MAX_MS in one tick), the lend's grow 64
(_move per move, set_spans, _apply_cells). Boot log boot_weg2_dkrnfnvfp4bbar1sw310272356_5ddd07f7ea_1027_235714.D.log: 37
FORMHP-ROOM-HANDBACK lines, 33 INTERRUPTED, e.g. ms=13020.5 with shrink_ms=109.3 + fill_ms=348.4 -- the rest was an
860 MiB residue the card could not pay ("card free 969 MiB - keep 912 ... pays no row back yet") and 26-28 restorable lent rows
no fill was owed for ("still open ... restorable=28|26"): the line stayed open until the next lend.

Pinned here:
* ``block_write_rows`` == n x ``block_write`` byte for byte (uint8 / float8 / bf16 fields, a float32 source cast to bf16, the
  exact-scale rule with NaN and inf on [E] and [E, 1] sidecars, no sidecar); a duplicate slot is refused (nothing written);
* ``_move_many`` == the per-move ``_move`` loop byte for byte (chains keep the loop);
* the async fill (CPU lane: inline) leaves every slot, the live map, the mirror, the holder and the published cells exactly as
  the old synchronous fill -- for several conversion batch sizes, on the shrink path and on the hand-back path;
* sliced: one batch per call while a decode runs, the map flips only after the job's event completed (never before);
* a lend (grow) stops an in-flight fill: nothing flips, every host expert's slot keeps its own bytes;
* a failing async fill flips nothing and the synchronous fill takes over (named);
* FORMHP-ROOM-HANDBACK closes once every restorable lent row is back (owed_mib = what the card cannot pay), opens no new line
  for the same rest, asks for a fill when a lent row has a free slot and no fill is owed; residue_mib of an INTERRUPTED line
  is the rest before the new lend; with the switch off the old behaviour.
"""

from __future__ import annotations

import copy
import importlib.util
import logging
import math
import os
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

H, C = ke.TIER_HOST, ke.TIER_CPU
SIDES = ("gs13_f32", "gs2_f32")
SHAPES = {"w13": ((4, 6), torch.uint8), "w2": ((3, 4), torch.uint8), "s13": ((2, 3), torch.float8_e4m3fn),
          "s2": ((2,), torch.float8_e4m3fn), "gs13": ((1,), torch.bfloat16), "gs2": ((1,), torch.bfloat16)}


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_pkgg_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")
HB = _sibling("test_formhp_handback_1027")


@pytest.fixture(autouse=True)
def _reset():
    ke.set_boot_tokens(None)
    ke.install(None)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


def _field(g, n, shape, dt, src_f32=False):
    if dt in (torch.uint8, torch.float8_e4m3fn):
        t = torch.randint(0, 256, (n,) + shape, generator=g, dtype=torch.uint8)  # raw bytes, float8 NaN codes included
        return t if dt == torch.uint8 else t.view(torch.float8_e4m3fn)
    t = torch.randn((n,) + shape, generator=g)
    return t if src_f32 else t.to(dt)


def _block(S, seed, sides=True):
    g = torch.Generator().manual_seed(seed)
    ns = {f: _field(g, S, sh, dt) for f, (sh, dt) in SHAPES.items()}
    if sides:
        ns["gs13_f32"] = torch.randn(S, generator=g)  # the [E] form
        ns["gs2_f32"] = torch.randn(S, 1, generator=g)  # the [E, 1] form
    return types.SimpleNamespace(**ns)


def _bytes(blk):
    out = {}
    for f in SC.MARLIN_FIELDS + SIDES:
        t = getattr(blk, f, None)
        if t is not None:
            out[f] = t.reshape(-1).view(torch.uint8).clone()
    return out


def _same(a, b):
    assert a.keys() == b.keys()
    for f in a:
        assert torch.equal(a[f], b[f]), f


def _clone_block(blk):
    return types.SimpleNamespace(**{k: v.clone() for k, v in vars(blk).items()})


# ---------------------------------------------------------------------------------------------------------------------------
# 1. the batched landing == the per-expert block_write
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sides", [True, False])
def test_block_write_rows_equals_block_write_per_expert(sides):
    x = _block(8, 1, sides=sides)
    y = _clone_block(x)
    g = torch.Generator().manual_seed(7)
    addrs = [5, 0, 3, 7]
    fields = {f: _field(g, 4, sh, dt, src_f32=(f in ("gs13", "gs2"))) for f, (sh, dt) in SHAPES.items()}
    assert fields["gs13"].dtype == torch.float32  # the cast copy_ makes, made by .to() here
    exact = torch.tensor([[1.5, 2.5], [math.nan, 3.0], [math.inf, math.nan], [-0.25, -math.inf]], dtype=torch.float32)
    for b, a in enumerate(addrs):
        SC.block_write(y, a, {f: t[b:b + 1] for f, t in fields.items()}, (float(exact[b, 0]), float(exact[b, 1])))
    assert SC.block_write_rows(x, addrs, fields, exact) is True
    _same(_bytes(x), _bytes(y))


def test_block_write_rows_refuses_a_duplicate_slot_and_writes_nothing():
    x = _block(6, 2)
    before = _bytes(x)
    g = torch.Generator().manual_seed(3)
    fields = {f: _field(g, 2, sh, dt) for f, (sh, dt) in SHAPES.items()}
    assert SC.block_write_rows(x, [4, 4], fields, torch.zeros(2, 2)) is False
    _same(_bytes(x), before)


def test_move_many_equals_the_per_move_loop(monkeypatch):
    def run(async_on, moves):
        monkeypatch.setattr(ke, "handback_async_on", lambda: async_on)
        ex = ke.HostKvElastic.__new__(ke.HostKvElastic)
        ex.store = types.SimpleNamespace(host=types.SimpleNamespace(blocks={0: _block(9, 11)}))
        ex._move_many(0, moves)
        return _bytes(ex.store.host.blocks[0])

    tail_into_holes = [(1, 8, 0), (2, 6, 2), (3, 7, 4)]  # a grow's form: sources >= k, destinations below it
    _same(run(True, tail_into_holes), run(False, tail_into_holes))
    chain = [(1, 5, 1), (2, 1, 0)]  # a destination that is also a source: the loop's order decides -- kept
    _same(run(True, chain), run(False, chain))


# ---------------------------------------------------------------------------------------------------------------------------
# 2. the async fill writes what the old fill wrote
# ---------------------------------------------------------------------------------------------------------------------------
class _DetMover:
    """The card mover on CPU tensors: stacked fields of the rows' own payloads (a float32 global scale, cast at the landing)."""

    mode = "gpu"
    batch = 2

    def __init__(self):
        self.calls = []
        self.fail = False

    def cpu_to_marlin_stacked(self, rows):
        if self.fail:
            raise RuntimeError("conversion launch failed (test)")
        self.calls.append(len(rows))
        fields = {f: torch.cat([r.payload[f] for r in rows], 0) for f in SC.MARLIN_FIELDS}
        return fields, torch.tensor([list(r.exact) for r in rows], dtype=torch.float32)


class _RealStore:
    """Host Marlin blocks of the live dtypes (uint8 / float8 / bf16 + fp32 sidecars) and CPU rows with per-row payloads."""

    def __init__(self, L, slots, cpu_rows):
        self.host = types.SimpleNamespace(blocks={l: _block(slots, 100 + l) for l in range(L)})
        self.cpu = {}
        for l in range(L):
            rows = []
            for r in range(cpu_rows):
                g = torch.Generator().manual_seed(1000 * l + r)
                pl = {f: _field(g, 1, sh, dt, src_f32=(f in ("gs13", "gs2"))) for f, (sh, dt) in SHAPES.items()}
                e0 = math.nan if r % 3 == 1 else 0.5 + r
                e1 = math.inf if r % 4 == 2 else -1.0 - l
                rows.append(types.SimpleNamespace(payload=pl, exact=(e0, e1)))
            self.cpu[l] = rows
        self.mover = _DetMover()
        self.writes = []

    def write(self, tier, l, addr, staged):
        self.writes.append((tier, l, addr))
        if tier == H:
            fields, exact = staged
            SC.block_write(self.host.blocks[l], addr, fields, exact)
        else:
            self.cpu[l][addr] = staged

    def write_host_rows(self, l, addrs, fields, exact):
        self.writes.append((H, l, tuple(addrs)))
        return SC.block_write_rows(self.host.blocks[l], addrs, fields, exact)

    def read(self, tier, l, addr):  # the host-converter path is never taken with a card mover
        raise AssertionError("read")


def _real_world(fast=False):
    w = KV._world()
    rs = _RealStore(w.L, 6, 9)
    w.store = rs
    w.ex.store = rs
    w.holds = []
    w.ex.hold = w.holds.append
    if fast:  # build_for_host wires publish_fast (the host-copy digest) when the switch is on
        w.fast_pub = []
        w.ex.publish_fast = lambda cells: (w.fast_pub.append(1), w.pub.append(np.array(cells)))
    return w


def _state(w):
    return ({l: _bytes(w.store.host.blocks[l]) for l in range(w.L)}, w.live.tier_of.clone(), w.live.slot_of.clone(),
            w.live.cpu_row.clone(), np.array(w.mirror.tier_of).copy(), np.array(w.mirror.slot_of).copy(),
            np.array(w.mirror.cpu_row).copy(), copy.deepcopy(w.ex.holder))


def _same_state(a, b):
    for l in a[0]:
        _same(a[0][l], b[0][l])
    for i in (1, 2, 3):
        assert torch.equal(a[i], b[i]), i
    for i in (4, 5, 6):
        assert np.array_equal(a[i], b[i]), i
    assert a[7] == b[7]


def _published(w):
    return sorted(tuple(map(int, c)) for arr in w.pub for c in np.asarray(arr).reshape(-1, 5))


@pytest.mark.parametrize("fill_batch", [None, 1, 3, 5])
def test_async_fill_after_a_shrink_is_bit_identical_to_the_old_fill(monkeypatch, fill_batch):
    worlds = {}
    for on in (False, True):
        monkeypatch.setattr(ke, "handback_async_on", lambda on=on: on)
        w = _real_world(fast=on)
        w.ex.fill_batch = fill_batch
        w.ex.grow(7000)  # 6 -> 3 slots per layer: 3 standby flips + moves per layer (the batched moves when on)
        w.ex.shrink(1000)  # 3 -> 6: the fill takes the 3 hottest CPU experts per layer into the free slots
        fill = w.ex.changes[-1]
        assert fill.direction == "fill" and fill.promoted == 6
        assert ("async=1" in fill.note) is on and w.ex._fill_job is None and w.ex._want_fill is False
        assert not on or len(w.fast_pub) == 2  # the grow's record and the fill's record digest the host copy
        worlds[on] = w
    _same_state(_state(worlds[False]), _state(worlds[True]))
    assert _published(worlds[False]) == _published(worlds[True])
    assert any(isinstance(a, tuple) for _t, _l, a in worlds[True].store.writes)  # batched landings, not per expert
    assert not any(isinstance(a, tuple) for _t, _l, a in worlds[False].store.writes)


def test_async_hand_back_fill_is_bit_identical_to_the_old_one(monkeypatch):
    worlds = {}
    for on in (False, True):
        monkeypatch.setattr(ke, "handback_async_on", lambda on=on: on)
        w = _real_world()
        w.ex.set_transient(600)  # the chunk room lends 3 rows per layer
        w.ex.handback_start("prefill-done")
        w.ex.handback_mark_end()
        w.ex.set_transient(0)
        hb = w.ex.handback_check()
        assert hb and hb["lent_back"] == 6 and hb["rows"] == 6
        worlds[on] = w
    _same_state(_state(worlds[False]), _state(worlds[True]))
    assert _published(worlds[False]) == _published(worlds[True])


# ---------------------------------------------------------------------------------------------------------------------------
# 3. sliced, flipped only after the event, stopped by a lend, aborted by name
# ---------------------------------------------------------------------------------------------------------------------------
class _Ev:
    def __init__(self):
        self.done = False

    def query(self):
        return self.done


class _HeldLane(ke._FillLane):
    """A fill lane whose done event completes only when the test says so (the GPU still copying)."""

    last = None

    def __init__(self, dev):
        self.dev, self.cuda, self.stream = dev, False, None
        self.ordered = []

    def record(self):
        _HeldLane.last = _Ev()
        return _HeldLane.last

    def order_after(self, ev):
        self.ordered.append(ev)


def _host_count(w):
    return [int((w.live.tier_of[l] == H).sum()) for l in range(w.L)]


def test_sliced_fill_issues_one_batch_per_tick_and_flips_only_after_its_event(monkeypatch):
    ref = _real_world()
    ref.ex.grow(7000)
    ref.ex.shrink(1000)  # the reference: the whole fill in one call (no decode hint)
    monkeypatch.setattr(ke, "_FillLane", _HeldLane)
    monkeypatch.setattr(ke, "handback_slice_ms", lambda: 1e-9)  # one batch per call
    w = _real_world()
    w.ex.fill_batch = 2
    w.ex.grow(7000)
    n_pub = len(w.pub)
    w.ex.decode_live_hint = True  # a decode round runs: the issue is sliced
    w.ex.shrink(1000)
    assert w.store.mover.calls == [2] and w.ex._fill_job is not None and not w.ex._fill_job["issued"]
    calls = 1
    while not w.ex._fill_job["issued"]:
        assert w.ex.fill_free() is None
        calls += 1
        assert len(w.store.mover.calls) == calls  # exactly one conversion launch per tick
        assert _host_count(w) == [3, 3] and len(w.pub) == n_pub  # nothing flipped, nothing published
        assert w.holds[-1] is True  # the cascade is held while the fill is in flight
    assert w.store.mover.calls == [2, 1, 2, 1]
    for _ in range(3):  # every batch issued, the copies still running: no flip, no record
        assert w.ex.fill_free() is None and _host_count(w) == [3, 3] and len(w.pub) == n_pub
    _HeldLane.last.done = True
    ch = w.ex.fill_free()
    assert ch is not None and ch.promoted == 6 and "async=1" in ch.note and "ticks=4" in ch.note
    assert _host_count(w) == [6, 6] and len(w.pub) == n_pub + 1 and w.ex._fill_job is None
    _same_state(_state(ref), _state(w))


def test_a_busy_channel_lands_the_flip_at_the_next_tick(monkeypatch):
    monkeypatch.setattr(ke, "_FillLane", _HeldLane)
    w = _real_world()
    w.ex.grow(7000)
    w.ex.shrink(1000)
    _HeldLane.last.done = True
    w.state["busy"] = "the last table record is not acked by both peers yet"
    assert w.ex.fill_free() is None and _host_count(w) == [3, 3] and w.ex._fill_job["land_waits"] == 1
    w.state["busy"] = None
    assert w.ex.fill_free().promoted == 6 and _host_count(w) == [6, 6]


def test_a_lend_stops_an_in_flight_fill_and_nothing_flips(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_FILL_KEEP", "0")  # what a stop threw away before (now it lands with the lend: test_formhp_fill_keep_1226)
    monkeypatch.setattr(ke, "_FillLane", _HeldLane)
    monkeypatch.setattr(ke, "handback_slice_ms", lambda: 1e-9)
    w = _real_world()
    orig = {l: _bytes(w.store.host.blocks[l]) for l in range(w.L)}  # expert e's Marlin bytes sit in slot e at the start
    w.ex.fill_batch = 2
    w.ex.grow(7000)
    w.ex.decode_live_hint = True
    w.ex.shrink(1000)  # one batch of the fill issued, its copies in flight
    job = w.ex._fill_job
    assert job is not None
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        w.ex.grow(7000)  # the next long prompt lends again (the KV stage stands for the chunk room's grow here)
    assert w.ex._fill_job is None and w.ex.counters["fill_stopped"] == 1 and job["lane"].ordered  # the stream waits on it
    assert "fill stopped by a grow" in caplog.text and "nothing flipped" in caplog.text
    assert _host_count(w) == [3, 3] and all(c.direction != "fill" for c in w.ex.changes)
    for l in range(w.L):
        t = w.live.tier_of[l].numpy()
        for e in np.nonzero(t == H)[0].tolist():
            s = int(w.live.slot_of[l][e])
            blk = w.store.host.blocks[l]
            for f in SC.MARLIN_FIELDS:
                n = getattr(blk, f)[0].numel() * getattr(blk, f).element_size()
                assert torch.equal(_bytes(blk)[f][s * n:(s + 1) * n], orig[l][f][e * n:(e + 1) * n]), (l, e, s, f)
    assert w.ex._want_fill  # the slots stay owed


def test_a_failing_async_fill_flips_nothing_and_the_old_fill_takes_over(caplog):
    w = _real_world()
    w.ex.grow(7000)
    w.store.mover.fail = True
    with caplog.at_level(logging.ERROR, logger=ke.logger.name):
        w.ex.shrink(1000)
    assert "async fill OFF for this boot" in caplog.text and w.ex._fill_async_broken
    assert _host_count(w) == [3, 3] and w.ex._want_fill and w.ex._fill_job is None
    w.store.mover.fail = False
    ch = w.ex.fill_free()
    assert ch.promoted == 6 and "async=1" not in ch.note  # the synchronous fill
    assert _host_count(w) == [6, 6]


# ---------------------------------------------------------------------------------------------------------------------------
# 4. FORMHP-ROOM-HANDBACK: closed when every restorable row is back, the rest owed by name
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_formb125_a_rest_the_card_cannot_pay_closes_the_line_as_owed(caplog, monkeypatch):
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)  # the repay at the end is a give-back without a hand-back (held else)
    w = HB._lent_world()
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.ex.set_transient(400)  # the card pays one row per layer back now; the rest waits for VRAM (chunk_fit: room_owed)
    w.ex.room_owed = True
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        hb = w.ex.handback_check()
    assert hb is not None and hb["owed_mib"] == 400 / 2**20 and hb["lent_back"] == 2 and not hb["interrupted"]
    line = [r.getMessage() for r in caplog.records if ke.HANDBACK_MARK in r.getMessage()][-1]
    assert "owed_mib=0.0" in line and "INTERRUPTED" not in line and "fill_wall_ms=" in line
    w.ex.handback_start("prefill-done")  # the idle path asks every round: the same owed rest opens no new line
    assert w.ex._handback is None
    w.ex.set_transient(0)  # the card pays the rest: lines again
    w.ex.handback_start("prefill-done")
    assert w.ex._handback is not None


def test_the_old_switch_keeps_the_line_open_on_an_owed_rest(monkeypatch):
    monkeypatch.setattr(ke, "handback_async_on", lambda: False)
    w = HB._lent_world()
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.ex.set_transient(400)
    w.ex.room_owed = True
    assert w.ex.handback_check() is None and w.ex._handback is not None


def test_a_restorable_lent_row_without_an_owed_fill_asks_for_one():
    w = HB._lent_world()
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.state["busy"] = "a round is in flight"
    w.ex.set_transient(0)  # rows mapped back, the fill waits for the channel
    w.ex._want_fill = False  # what formb125 showed: restorable rows, no fill owed (protected / freed later)
    w.state["busy"] = None
    assert w.ex.handback_check() is None
    assert w.ex._want_fill and w.ex._fill_why == "handback-rest"
    w.ex.fill_free()
    hb = w.ex.handback_check()
    assert hb and hb["lent_back"] == 6 and hb["owed_mib"] == 0.0


def test_an_interrupted_line_names_the_rest_before_the_new_lend():
    w = HB._lent_world()
    w.ex.handback_start("last-chunk")
    w.ex.set_transient(400)
    w.ex.set_transient(600)  # the next lend interrupts it
    assert w.ex.last_handback["interrupted"] and w.ex.last_handback["residue_mib"] == 400 / 2**20  # was 600 (the new lend)


def test_repro_formb125_a_refused_lend_opens_no_empty_line_on_the_owed_rest(monkeypatch):
    """formb125: a lend refused (KV-AHEAD) left the 666 MiB owed rest, the idle path opened a hand-back
    on it -- "ms=218864.4 rows=0 fills=0 shrink_ms=0.0 fill_ms=0.0 ... INTERRUPTED": 219 s of a line with no work at all."""
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)
    w = HB._lent_world()
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.ex.set_transient(400)
    w.ex.room_owed = True
    assert w.ex.handback_check() is not None  # closed as owed
    w.state["busy"] = "the swap cascade is staging"  # the next lend is refused: nothing changes
    with pytest.raises(ke.ElasticRefused):
        w.ex.set_transient(600)
    assert w.ex.transient == 400
    w.ex.handback_start("prefill-done")  # the idle path asks again: the same owed rest, no new (empty) line
    assert w.ex._handback is None


def test_a_vram_refusal_halves_the_fill_batch_and_keeps_the_async_fill(caplog):
    """Review 28.10.: the fill stream's pool is its own and the give-back leaves only near-OOM + the decode cache free -- a
    batch that does not fit must not switch the async form off for the boot (the synchronous fill could OOM the same way)."""
    w = _real_world()
    w.ex.fill_batch = 2
    w.ex.grow(7000)
    w.store.mover.fail = True
    orig = w.store.mover.cpu_to_marlin_stacked

    def oom(rows):
        if w.store.mover.fail:
            w.store.mover.fail = False
            raise RuntimeError("CUDA out of memory. Tried to allocate 84.00 MiB (test)")
        return orig(rows)

    w.store.mover.cpu_to_marlin_stacked = oom
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        w.ex.shrink(1000)
    assert not w.ex._fill_async_broken and w.ex._fill_oom_batch == 1 and w.ex.counters["fill_oom"] == 1
    assert "VRAM refusal" in caplog.text and _host_count(w) == [3, 3] and w.ex._want_fill
    ch = w.ex.fill_free()
    assert ch.promoted == 6 and "async=1" in ch.note and "batch=1" in ch.note and _host_count(w) == [6, 6]
