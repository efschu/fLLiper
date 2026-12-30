# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-standby-1106: an EMPTY CPU tier (5-card form, two external V100 partners, every expert on a GPU, cpu_rest=0) keeps
RESERVE rows for standby / lend copies. CPU only.

Boot 1106_214156 (D.log): ``FORMHP-CPU-PLACE experts=0 standby=0`` -> ``FORMHP-KVELASTIC RESERVE: the CPU tier holds no expert to take
the row geometry from -- no reserve rows`` -> ``FORMHP-ROOM-RAM-COPY ON`` but "standby copies usable 0", every chunk-room lend
``ElasticUnpayable ... free CPU rows 0 of 0`` / ``KV-AHEAD: 480 of 480 victim(s) have no CPU copy yet``, 0 CHUNK-ROOM HOLD, chunks at 64
rows, ``FORMHP-KVSTREAM-STAGE deferred 92480->1048576``. The 3-card boot 1106_212321 of the same image: RESERVE rows=4952, the room copy
filled its band, 18 holds, chunks p50 4000-6600.

Pinned:
  * production ``append_reserve_rows`` with an empty CPU tier: one host expert of the checkpoint gives the row geometry; every layer gets
    as many uncommitted rows as it has host experts (the most a lend can demote, NOT the CPU experts); the ON line names them; a
    checkpoint expert copied into such a row (the room copy's checkpoint path) holds the boot's own CPU-row bytes; the peer cold share
    stays off by name (reserve rows are host-only); mutant (no probe) -> no row (the boot's state);
  * the executor with an empty CPU tier and those rows: the room RAM copy fills the lend band, the chunk room's lend FLIPS (converted 0,
    no host-slot read), also a wide lend; KV-AHEAD finds free rows and copies; the old state (0 rows) is the boot's refusal;
  * the prefill copies' rows (S5e, ``pinned_cpu_rows``) are no free row for the room copy / KV-AHEAD / the grow (mutant: unpinned ->
    overwritten);
  * a non-empty CPU tier: byte-identical (the source is never touched, no ON line, no pinned rows -> the same row maps);
  * FEATURE-EFFECT chunk-room: lends / lends_per_min / rows_fit_p50.
"""

from __future__ import annotations

import inspect
import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_kv_elastic_1026 as kt  # noqa: E402
from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_room_copy as rcm  # noqa: E402
from flliper.srt.layers.moe.formhp_swaps import TierTables  # noqa: E402
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

H, C, P1, P2 = ke.TIER_HOST, ke.TIER_CPU, ke.TIER_PEER1, ke.TIER_PEER2
S2, S3 = 4, 5  # the two V100 seats (formhp_placement.TIER_PEER_EXTRA_BASE)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    fe.reset_for_tests()
    monkeypatch.setattr(ke, "ahead_on", lambda: True)
    monkeypatch.setattr(ke, "ahead_sync_max", lambda: 0)
    monkeypatch.setattr(ke, "ladder_wait_s", lambda: 3.0)
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_RAM_COPY", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_RAM_COPY_MIB", raising=False)
    monkeypatch.setenv(rcm.LANES_ENV, "1")
    rcm.reset_rate()
    yield
    ke.set_boot_tokens(None)
    ke.install(None)
    fe.reset_for_tests()
    rcm.reset_rate()


# ------------------------------------------------------------------------------------------------------------------------------
# production rows: the synthetic NVFP4 checkpoint, a 5-card plan with cpu_rest = 0
# ------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def boot(tmp_path_factory):
    from test_formhp_construct_nvfp4_wp11b import make_boot

    return make_boot(tmp_path_factory.mktemp("v100standby"))


def _tables_cpu_rest_0(boot):
    """The boot's tables with every CPU-tier expert dealt to a V100 seat (tier 4, slot = its old CPU row): no expert on the CPU."""
    t = boot.tables
    tier, slot, row = (np.array(t.tier_of, copy=True), np.array(t.slot_of, copy=True), np.array(t.cpu_row, copy=True))
    m = tier == C
    assert m.any()  # the plan had a CPU rest -- the 3-card form
    slot[m] = row[m]
    row[m] = -1
    tier[m] = S2
    return types.SimpleNamespace(tier_of=tier, slot_of=slot, cpu_row=row, num_layers=int(t.num_layers))


class _CountingSource:
    def __init__(self, inner=None, forbid=False):
        from test_formhp_construct_nvfp4_wp11b import SyntheticNvfp4Source

        self.inner = inner or SyntheticNvfp4Source()
        self.forbid = forbid
        self.calls = []

    def native_expert(self, layer, expert):
        if self.forbid:
            raise AssertionError("the source was read although the CPU tier has rows")
        self.calls.append((layer, expert))
        return self.inner.native_expert(layer, expert)

    def layer_done(self, layer):
        pass


def test_empty_cpu_tier_keeps_reserve_rows_sized_by_the_host_experts(boot, caplog):
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
    from flliper.srt.layers.moe import formhp_peer_cold as pc

    t5 = _tables_cpu_rest_0(boot)
    src = _CountingSource()
    ca = fc.build_cpu_arenas(src.inner, t5)
    assert all(len(v) == 0 for v in ca.values())  # FORMHP-CPU-PLACE experts=0
    with caplog.at_level("INFO", logger=ke.logger.name):
        holder = ke.append_reserve_rows(ca, t5, source=src)
    assert holder == {l: {} for l in range(t5.num_layers)}
    assert len(src.calls) == 1  # ONE expert probed for the geometry
    l0, e0 = src.calls[0]
    ref0 = k.expert_from_native_projections(*(lambda ne: (ne.gate, ne.up, ne.down))(src.inner.native_expert(l0, e0)))
    total = 0
    for l in range(t5.num_layers):
        n_host = len(fc._layer_order(t5, l, H))
        assert n_host > 0 and len(ca[l]) == n_host  # sized by the host experts, not by the CPU experts (0)
        assert all(r._reserve and not r._filled and r._arena is None for r in ca[l])
        assert all(tuple(r.gu.shape) == tuple(ref0.gu.shape) and tuple(r.down.shape) == tuple(ref0.down.shape) for r in ca[l])
        total += n_host
    msgs = [m.getMessage() for m in caplog.records]
    assert any(f"RESERVE rows={total} " in m for m in msgs)
    on = [m for m in msgs if "RESERVE ON cpu_tier=empty" in m]
    assert len(on) == 1 and f"standby_rows={total} " in on[0] and f"checkpoint probe layer {l0} expert {e0}" in on[0]
    # the room copy's checkpoint path into such a row = the boot's CPU-row bytes of that expert
    e = fc._layer_order(t5, 0, H)[-1]
    ref = k.expert_from_native_projections(*(lambda ne: (ne.gate, ne.up, ne.down))(src.inner.native_expert(0, e)))
    rs = rcm.RowSource(None, src.inner)
    sc = rs.fill(ca[0][0], 0, e)
    assert torch.equal(ca[0][0].gu, ref.gu) and torch.equal(ca[0][0].down, ref.down) and sc == (ref.sg, ref.su, ref.sd)
    assert rs.stats["ckpt"] == 1
    # the peer cold share: nothing to share (reserve rows are host-only), off by name as before the fix
    with pytest.raises(ValueError, match="nothing to share"):
        pc.ColdShare.layout_for(ca)


def test_mutant_without_the_probe_an_empty_cpu_tier_has_no_row(boot, monkeypatch, caplog):
    """The boot's state: no geometry source -> no reserve row -> the lend finds no CPU row (see the world tests below)."""
    from flliper.srt import formhp_construct as fc

    t5 = _tables_cpu_rest_0(boot)
    ca = fc.build_cpu_arenas(_CountingSource().inner, t5)
    monkeypatch.setattr(ke, "_probe_row_geometry", lambda tables, source: (None, "mutant"))
    with caplog.at_level("WARNING", logger=ke.logger.name):
        ke.append_reserve_rows(ca, t5, source=_CountingSource())
    assert all(len(v) == 0 for v in ca.values())
    assert any("no reserve rows" in m.getMessage() for m in caplog.records)
    # and without a source handed in (the construct call before this fix)
    monkeypatch.undo()
    ke.append_reserve_rows(ca, t5)
    assert all(len(v) == 0 for v in ca.values())


def test_golden_a_cpu_rest_never_probes_and_keeps_the_rows(boot, caplog):
    """3-card form: the first CPU row gives the geometry, the source is never read, no ON line -- the rows are those of the call
    without a source (same count, shapes and strides per layer)."""
    from flliper.srt import formhp_construct as fc
    from test_formhp_construct_nvfp4_wp11b import SyntheticNvfp4Source

    a = fc.build_cpu_arenas(SyntheticNvfp4Source(), boot.tables)
    b = fc.build_cpu_arenas(SyntheticNvfp4Source(), boot.tables)
    with caplog.at_level("INFO", logger=ke.logger.name):
        ke.append_reserve_rows(a, boot.tables, source=_CountingSource(forbid=True))
    ke.append_reserve_rows(b, boot.tables)
    assert not any("cpu_tier=empty" in m.getMessage() for m in caplog.records)
    for l in a:
        assert len(a[l]) == len(b[l])
        for x, y in zip(a[l], b[l]):
            assert tuple(x.gu.shape) == tuple(y.gu.shape) and tuple(x.down.shape) == tuple(y.down.shape)
            assert bool(getattr(x, "_reserve", False)) == bool(getattr(y, "_reserve", False))
            assert x.gu.stride() == y.gu.stride() and x.down.stride() == y.down.stride()
    # no prefill copies: the free-row exclusions are the same objects as before
    d = {0: {1, 2}}
    assert ke._merge_rows(d, {}) is d


def test_construct_hands_the_checkpoint_source_to_the_reserve_rows():
    from flliper.srt import formhp_construct as fc

    src = inspect.getsource(fc)
    # review 1107: the construct's rows go through place_reserve_and_copies (copies first on an empty CPU tier)
    assert "append_reserve_rows(cpu_arenas, tables, source=source_factory())" in src
    assert "lambda: CheckpointExpertSource(boot.inputs.model_dir), lazy=lazy)" in src


# ------------------------------------------------------------------------------------------------------------------------------
# the executor with an empty CPU tier (kv_elastic's fake card)
# ------------------------------------------------------------------------------------------------------------------------------
class FakeSource:
    """Host storage (the room copy's source): the expert's own bytes (value = expert)."""

    def __init__(self):
        self.calls = []

    def fill(self, row, l, e):
        self.calls.append((l, e))
        row.v = float(e)
        return (1.0, 1.0, 1.0)

    def flush(self):
        pass


def _world5(n_rows=6, band=600, pinned=None):
    """2 layers, 12 experts: host 0..5 (slots 0..5, heat 9,1,8,2,7,3), 3080s 6..8, V100 seats 9..11 -- NO expert on the CPU tier.
    ``n_rows`` RESERVE rows per layer (uncommitted: no bytes until written; 6 = the host experts per layer, the production sizing).
    ``pinned`` {layer: {row: value}}: rows that hold a prefill copy (filled, never free)."""
    L, E = 2, 12
    tier = np.array([[H] * 6 + [P1, P1, P2] + [S2, S2, S3]] * L, np.uint8)
    slot = np.array([list(range(6)) + [0, 1, 0] + [0, 1, 0]] * L, np.int16)
    row = np.full((L, E), -1, np.int32)
    store = kt.FakeStore(L, 6, n_rows)
    for l in range(L):
        for e in range(6):
            store.put_host(l, e, e)
        for r in store.cpu[l]:
            r._reserve, r._filled = True, False
        for r, v in (pinned or {}).get(l, {}).items():
            store.cpu[l][r].v, store.cpu[l][r]._filled = float(v), True
    live = ExpertTierMap(torch.from_numpy(tier.copy()), torch.from_numpy(slot.copy()), torch.from_numpy(row.copy()))
    mirror = TierTables(tier.copy(), slot.copy(), row.copy())
    spans = kt.FakeSpans()
    rb = 100
    arena = ke.ArenaRows([ke._RowTensor(l, "w13", 0x1000 * (l + 1), V.RowTensorGeom(f"L{l}.w13", 6, 6, rb, 6 * rb), True)
                          for l in range(L)], 6, 100, spans)
    arena.freed = lambda k: (6 - k) * rb * L

    class Kv:
        def need(self, tokens, boot):
            return (tokens - boot) // 10

        def mapped(self, tokens):
            return tokens // 10

        def map(self, tokens):
            return 0

    heat = np.array([[9, 1, 8, 2, 7, 3, 0, 0, 0, 5, 6, 4]] * L, np.float64)
    pub, state = [], {"busy": None}
    ex = ke.HostKvElastic(live_map=live, mirror=mirror, heat=lambda: heat, store=store,
                          publish=lambda cells: pub.append(np.array(cells)), ready=lambda: state["busy"],
                          arena=arena, kv=Kv(), boot_tokens=1000, holder={l: {} for l in range(L)}, background=False)
    w = types.SimpleNamespace(ex=ex, live=live, mirror=mirror, store=store, spans=spans, pub=pub, state=state, L=L, heat=heat)
    store.host_reads = []
    base_read, base_write = store.read, store.write

    def read(t, l, addr):
        if t == H:
            store.host_reads.append((l, addr))
        return base_read(t, l, addr)

    def write(t, l, addr, staged):
        base_write(t, l, addr, staged)
        if t == C:
            ke.mark_row_written(store.cpu[l][addr])

    def adopt_row(l, r, scales):  # production: HostSwapStore.write -> mark_row_written (+ pin, door)
        ke.mark_row_written(store.cpu[l][r])

    def copy_row_bytes(l, r, g):  # the KV-AHEAD copy-down's write
        store.cpu[l][r].v = float(g) - 1000 * l
        ke.mark_row_written(store.cpu[l][r])
        return 1

    store.read, store.write, store.adopt_row, store.copy_row_bytes = read, write, adopt_row, copy_row_bytes
    t = {"now": 100.0}
    ex.clock = lambda: t["now"]
    w.t = t
    ex.commits = lambda: 0
    if pinned:
        ex.pinned_rows = lambda: {l: set(rows) for l, rows in pinned.items()}
    w.src = FakeSource()
    w.rc = rcm.RoomRamCopy(ex, w.src, background=False, band_bytes=band)
    ex.room_copy = w.rc
    return w


def _fill_band(w):
    assert w.rc.pump() == "started"
    w.t["now"] += rcm.SCAN_S + 0.1
    assert w.rc.pump() == "ready"


def _copies(ex, l):
    tier = np.asarray(ex.mirror.tier_of[l])
    return {e: r for r, e in ex.holder[l].items() if int(tier[e]) == H}


def test_empty_cpu_tier_room_copy_fills_the_band_and_the_lend_flips():
    w = _world5()
    _fill_band(w)
    assert w.rc.band == {0: [1, 3, 5], 1: [1, 3, 5]} and w.rc.coverage() == 1.0  # standby copies usable 6 (boot: 0)
    for l in range(2):
        cp = _copies(w.ex, l)
        assert set(cp) == {1, 3, 5} and all(w.store.cpu[l][r].v == float(e) for e, r in cp.items())
    ch = w.ex.set_transient(600)  # the chunk room lends 3 slots per layer
    assert (ch.k_to, ch.demoted, ch.converted, ch.standby) == (3, 6, 0, 6)
    assert w.store.host_reads == []  # a flip: no host-slot read, no D2H
    kt._host_bytes_match(w)


def test_empty_cpu_tier_wide_lend_goes_through():
    """A wide chunk's room: 5 of 6 host slots per layer -- the reserve sizing (= host experts) carries every victim."""
    w = _world5(band=1000)
    _fill_band(w)
    assert w.rc.coverage() == 1.0
    ch = w.ex.set_transient(1000)
    assert (ch.k_to, ch.demoted, ch.converted, ch.standby) == (1, 10, 0, 10)
    assert w.store.host_reads == []
    kt._host_bytes_match(w)


def test_empty_cpu_tier_kv_ahead_finds_free_rows_and_copies():
    w = _world5()
    w.ex.room_copy = None
    with pytest.raises(ke.ElasticRefused, match="no CPU copy yet"):
        w.ex.set_transient(600)  # sync bound 0: the copies are not there yet (the copy-down runs, the caller widens later)
    # free rows found: the refusal itself started the copy-down (boot: "free CPU rows 0 of 0"); a second ask changes nothing
    reads = sorted((l, s) for l in range(2) for s in (1, 3, 5))
    assert w.ex._ahead_job is not None and sorted(w.store.host_reads) == reads
    w.ex.ahead_target(3, why="room", urgent=True)
    w.t["now"] += ke.AHEAD_SCAN_S + 0.01
    w.ex.ahead_pump()
    assert w.ex._ahead_job is None and sorted(w.store.host_reads) == reads
    ch = w.ex.set_transient(600)  # ... and the caller widens over the copies, no host slot is read again
    assert (ch.k_to, ch.demoted, ch.converted, ch.standby) == (3, 6, 0, 6) and sorted(w.store.host_reads) == reads


def test_old_state_no_row_is_the_boot_refusal():
    """The control (= the boot before this fix): an empty CPU tier WITHOUT reserve rows -- the room copy has no row, the lend is refused
    for want of a CPU row (the 64-row chunks of 1106_214156)."""
    w = _world5(n_rows=0)
    w.rc.pump()
    assert w.rc.coverage() < 1.0 and not any(_copies(w.ex, l) for l in range(2))
    with pytest.raises(ke.ElasticRefused, match="no CPU row|no CPU copy"):
        w.ex.set_transient(600)


def test_prefill_copy_rows_are_never_free():
    """S5e: rows 0 of each layer hold a prefill copy of a V100 expert (value 99). The room copy, KV-AHEAD and the grow leave them alone."""
    pinned = {0: {0: 99}, 1: {0: 99}}
    w = _world5(n_rows=7, pinned=pinned)
    assert w.ex._cascade_rows() == {0: {0}, 1: {0}}
    _fill_band(w)
    w.ex.set_transient(600)
    for l in range(2):
        assert w.store.cpu[l][0].v == 99.0 and 0 not in w.ex.holder[l] and int((w.mirror.cpu_row[l] == 0).sum()) == 0
    kt._host_bytes_match(w)


def test_mutant_unpinned_prefill_rows_get_overwritten():
    pinned = {0: {0: 99}, 1: {0: 99}}
    w = _world5(n_rows=7, pinned=pinned)
    w.ex.pinned_rows = lambda: {}  # mutant: the cascade's pinned rows not handed to the executor
    _fill_band(w)
    w.ex.set_transient(600)
    assert any(w.store.cpu[l][0].v != 99.0 for l in range(2))


def test_executor_wiring_hands_the_pinned_rows_over():
    src = inspect.getsource(ke)
    assert 'ex.pinned_rows = lambda: getattr(drv, "pinned_cpu_rows", None) or {}' in src


# ------------------------------------------------------------------------------------------------------------------------------
# FEATURE-EFFECT chunk-room: lends per minute and the chunk width the room carries
# ------------------------------------------------------------------------------------------------------------------------------
def _line():
    now = time.monotonic()
    fe._STATE["t0"] = now
    return [ln for ln in fe.tick(now + 61) if " name=chunk-room " in ln]


def test_effect_line_names_lends_per_minute_and_the_width():
    import flliper.srt.feature_effect_lines as fel

    fel.chunk_room(900, 900, False, 384, True)
    fel.chunk_room(900, 900, False, 4096, False)
    fel.chunk_room(900, 0, True, 64, True)  # the boot's refusal: no CPU row, the width stays 64
    kv = dict(t.partition("=")[::2] for t in _line()[0].split()[1:])
    assert kv["lends"] == "2" and kv["rows_fit_n"] == "3" and kv["rows_fit_p50"] == "384"
    assert 1.5 < float(kv["lends_per_min"]) <= 2.0  # 2 lends in the ~61 s window
    assert kv["refused_no_cpu_row"] == "1"
