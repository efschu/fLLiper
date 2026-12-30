# SPDX-License-Identifier: Apache-2.0
"""formhp-nospare-b5-1113 NS4B5: the V100 device buffer -- LAND converts into a small buffer of the V100 instead of a free arena row, COMMIT copies device to device into the
home of the expert that leaves; a V100 arrival then needs NO free row. K1F after READY: t4 (V100 x16, 0 spare homes) = 63 % of the no_spare lacks.

CPU doubles only: a bare ``V100Ingest`` over small CPU tensors (the writer / check monkeypatched: the real ones need the sm70 ops), ``OneCatArenaIO`` over a fake ingest, the real
``PeerSwapData.commit`` with a fake arena hook, the host's admission / flip remap / take check. Pinned: the buffer converts + checks outside the arena and leaves the slot table alone;
the COMMIT validates ALL items first (never a copy over an expert that stays), copies the bytes, replaces the owner that leaves; the hook answers STAGE only for a PAIR cell without a free
row (a free row keeps its old path), within the card's staging room and the switches; the peer commit hands staged experts to the hook with the experts that leave; the host asks the V100
tier for no spare and the flip remap keeps a vacated home for a V100 arrival that has none.
"""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.formhp_placement import TIER_HOST, TIER_PEER1  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat as ar  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_cpuswap_1026 import nv  # noqa: E402,F401  (module fixture: the synthetic NVFP4 boot)

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

T4 = 4
NSH = 2
FIELDS = {"w13": ((3,), torch.int32), "w2": ((2,), torch.int32), "c13": ((2,), torch.uint8), "c2": ((1,), torch.uint8), "g13": ((2,), torch.float32), "g2": ((1,), torch.float32)}


@pytest.fixture(autouse=True)
def _prod_defaults(monkeypatch):
    for k in ("FLLIPER_FORMHP_SWAP_INPLACE", "FLLIPER_FORMHP_V100_STAGE", "FLLIPER_FORMHP_PAIR_STAGE"):
        monkeypatch.delenv(k, raising=False)   # the production defaults (the formhp conftest turns V100_STAGE off for the older suites)


# ------------------------------------------------------------------------------------------------------------- a bare V100Ingest on CPU
def _ing(cap=3, experts=(10, 11, 12)):
    ing = ar.V100Ingest.__new__(ar.V100Ingest)
    ing.X = types.SimpleNamespace(NSH=NSH)
    ing.grouped = False
    ing.dev = torch.device("cpu")
    arena = {k: torch.zeros((cap * NSH,) + shp, dtype=dt) for k, (shp, dt) in FIELDS.items()}
    g2l = torch.full((1, 32), -1, dtype=torch.int32)
    for i, e in enumerate(experts):
        g2l[0, e] = i
        for k in arena:
            arena[k][i * NSH:(i + 1) * NSH] = 100 + e      # the leaving owner's bytes
    ing.x = types.SimpleNamespace(view=lambda L: arena, layers=[0], li={0: 0}, g2l=g2l, experts={0: list(experts)})
    ing.cap = {0: cap}
    ing.owner = {0: np.array(list(experts) + [-1] * (cap - len(experts)), np.int32)}
    ing.state = {0: np.array([ar.LIVE] * len(experts) + [ar.FREE] * (cap - len(experts)), np.int8)}
    ing._fence = {}
    ing.E = 32
    ing.stats = {"ingest": 0, "release": 0, "publish": 0, "export": 0, "ingest_ms": [], "check_fail": 0, "staged": 0, "stage_commit": 0, "stage_drop": 0}
    ing.staged = {}
    ing._ws = (torch.empty(NSH, 1, 1), None, "private 2 sub-slots")
    stores = []
    ing._g2l_store = lambda L, e, val, stream: stores.append((int(L), int(e), int(val)))
    ing._stores = stores

    def write(L, l, e, raw, view=None):
        for k in view:
            view[k][l * NSH:(l + 1) * NSH] = e + 1       # the converted bytes of expert e
        return None, None

    ing._write_slot = write
    ing._check_slot = lambda L, l, p13, p2, view=None: torch.zeros(5, dtype=torch.bool)
    ing._arena = arena
    return ing


def test_the_buffer_converts_and_checks_outside_the_arena_and_leaves_the_slot_table_alone():
    ing = _ing()
    assert ing.stage_supported() and ing.free_slots(0) == []                    # no free row anywhere
    view = ing.alloc_stage_view(1)
    assert {k: tuple(v.shape) for k, v in view.items()} == {k: (NSH,) + shp for k, (shp, _dt) in FIELDS.items()}
    ing.ingest_native(0, 5, {}, stage=(view, 0, 7))
    assert (0, 5) in ing.staged and ing.staged[(0, 5)][2] == 7
    assert list(ing.state[0]) == [ar.LIVE] * 3 and list(ing.owner[0]) == [10, 11, 12]   # not held, not routed, no slot taken
    assert ing.local_of(0, 5) is None and ing.staged_bytes() == ing.stage_bytes_per_expert() > 0
    assert torch.equal(view["w13"], torch.full_like(view["w13"], 6))             # the converted bytes live in the buffer
    assert torch.equal(ing._arena["w13"][NSH:2 * NSH], torch.full((NSH, 3), 111, dtype=torch.int32))   # the arena still holds the leaving owner's


def test_a_failed_check_stages_nothing():
    ing = _ing()
    ing._check_slot = lambda L, l, p13, p2, view=None: torch.tensor([False, True, False, False, False])
    with pytest.raises(ar.V100IngestError, match="not staged"):
        ing.ingest_native(0, 5, {}, stage=(ing.alloc_stage_view(1), 0, 7))
    assert not ing.staged and ing.stats["check_fail"] == 1


def test_the_grouped_form_and_the_512_view_op_keep_the_named_refusal():
    ing = _ing()
    ing.grouped = True
    assert ing.stage_supported() is False
    with pytest.raises(ar.V100IngestError, match="cannot convert into a buffer"):
        ing.ingest_native(0, 5, {}, stage=(ing.alloc_stage_view(1), 0, 7))
    ing.grouped = False
    ing._ws = (torch.empty(512, 1, 1), None, "private 512 sub-slots (the op refused 4)")
    assert ing.stage_supported() is False


def test_the_commit_copies_the_buffer_into_the_home_of_the_expert_that_leaves():
    ing = _ing()
    ing.ingest_native(0, 5, {}, stage=(ing.alloc_stage_view(1), 0, 7))
    moved = ing.commit_staged([(0, 5, 1)], leaving={(0, 11)})
    assert moved > 0
    for k in FIELDS:
        assert torch.equal(ing._arena[k][NSH:2 * NSH], torch.full_like(ing._arena[k][NSH:2 * NSH], 6)), k    # expert 5's bytes are in the home of expert 11
        assert torch.equal(ing._arena[k][0:NSH], torch.full_like(ing._arena[k][0:NSH], 110)), k               # the neighbours are untouched
    assert ing.owner[0][1] == 5 and ing.state[0][1] == ar.LANDED and ing.local_of(0, 5) == 1 and ing.local_of(0, 11) is None
    assert (0, 11, -1) in ing._stores                                            # the outgoing owner no longer routes to the home
    assert not ing.staged and ing.stats["stage_commit"] == 1
    assert ing.x.experts[0] == [10, 5, 12]                                       # the peer's positional list follows the owners


def test_the_commit_never_copies_over_an_expert_that_stays_and_is_all_or_nothing():
    ing = _ing()
    ing.ingest_native(0, 5, {}, stage=(ing.alloc_stage_view(1), 0, 7))
    ing.ingest_native(0, 6, {}, stage=(ing.alloc_stage_view(1), 0, 7))
    before = {k: v.clone() for k, v in ing._arena.items()}
    with pytest.raises(ar.V100IngestError, match="does not leave"):
        ing.commit_staged([(0, 5, 1), (0, 6, 2)], leaving={(0, 11)})              # home 2 holds expert 12, which stays: the WHOLE commit is refused
    assert all(torch.equal(before[k], ing._arena[k]) for k in before)             # item 1 was not applied either
    assert (0, 5) in ing.staged and (0, 6) in ing.staged and list(ing.owner[0]) == [10, 11, 12] and not ing._stores
    with pytest.raises(ar.V100IngestError, match="named by two"):
        ing.commit_staged([(0, 5, 1), (0, 6, 1)], leaving={(0, 11)})
    with pytest.raises(ar.V100IngestError, match="not staged"):
        ing.commit_staged([(0, 9, 1)], leaving={(0, 11)})
    ing.state[0][1] = ar.LENT
    with pytest.raises(ar.V100IngestError, match="LENT"):
        ing.commit_staged([(0, 5, 1)], leaving={(0, 11)})


def test_a_free_home_takes_the_buffer_too():
    ing = _ing(cap=4, experts=(10, 11, 12))
    ing.ingest_native(0, 5, {}, stage=(ing.alloc_stage_view(1), 0, 7))
    ing.commit_staged([(0, 5, 3)], leaving=set())                                # slot 3 is FREE: no owner to replace
    assert ing.owner[0][3] == 5 and ing.state[0][3] == ar.LANDED and not ing._stores     # no owner replaced: no g2l store


def test_staged_buffers_of_an_earlier_job_are_released_and_the_byte_count_follows():
    ing = _ing()
    ing.ingest_native(0, 5, {}, stage=(ing.alloc_stage_view(1), 0, 3))
    ing.ingest_native(0, 6, {}, stage=(ing.alloc_stage_view(1), 0, 4))
    assert ing.staged_bytes() == 2 * ing.stage_bytes_per_expert()
    assert ing.drop_staged(4) == 1 and list(ing.staged) == [(0, 6)] and ing.staged_bytes() == ing.stage_bytes_per_expert()
    assert ing.drop_staged() == 1 and not ing.staged and ing.staged_bytes() == 0


# ------------------------------------------------------------------------------------------------------------- OneCatArenaIO over a fake ingest
class _FakeIng:
    def __init__(self, free=(), supported=True, room_each=1000):
        self.dev = torch.device("cpu")
        self.free, self.supported, self.room_each = list(free), supported, room_each
        self.calls, self.staged, self.dropped, self.committed = [], {}, [], []
        self.cap = 8

    def capacity(self, L):
        return self.cap

    def free_slots(self, L):
        return list(self.free)

    def local_of(self, L, e):
        return None

    def holds(self, L, live_only=False):
        return []

    def stage_supported(self):
        return self.supported

    def stage_bytes_per_expert(self):
        return self.room_each

    def staged_bytes(self):
        return self.room_each * len(self.staged)

    def alloc_stage_view(self, n=1):
        return {"w13": torch.zeros(1)}

    def drop_staged(self, older_than=None):
        self.dropped.append(older_than)
        return 0

    def ingest_payload(self, L, e, buf, **kw):
        self.calls.append((L, e, kw))
        if "stage" in kw:
            self.staged[(L, e)] = kw["stage"]
        elif kw.get("slot") in self.free:
            self.free.remove(kw["slot"])
        return kw.get("slot", 0)

    def commit_staged(self, items, leaving=None, *, stream=None, round_stream=None):
        self.round_stream_seen = round_stream
        self.committed.append((list(items), leaving))
        return 123

    def release(self, L, e, stream=None):
        return 0


def _io(ing, **kw):
    return ar.OneCatArenaIO(ing, mb_mode="payload", errors=(ar.V100IngestError,), **kw)


def _peer(pair=((0, 4),), room=None, rows=2):
    codec = types.SimpleNamespace(for_layer=lambda layer: types.SimpleNamespace(nbytes=16))
    mb = types.SimpleNamespace(rows=lambda seat, direction, k0, n: torch.zeros((n, 64), dtype=torch.uint8), codec=codec)
    return types.SimpleNamespace(mailbox=mb, seat=2, pair_cells=set(pair), my_tier=T4, tier_map=types.SimpleNamespace(tier_of=np.zeros((1, 16), np.int64)),
                                 stage_room_bytes=lambda: room, leaving={(0, 9)})


def test_a_pair_cell_without_a_free_row_is_staged_not_refused():
    ing = _FakeIng(free=[])
    io = _io(ing)
    io.begin_job(7)
    moved, _dev = io.land_run(_peer(), [(0, 0, 4, 11)])
    assert ing.calls and "stage" in ing.calls[0][2] and ing.calls[0][2]["stage"][1:] == (0, 7) and "slot" not in ing.calls[0][2]
    assert io.stats["staged"] == 1 and io._job == [] and moved == 16                 # nothing is HELD: a rollback has nothing to release
    assert ing.dropped == [7]                                                        # the job's start released the buffers of earlier jobs
    assert io.has_staged(0, 4) is True and io.has_staged(0, 5) is False


def test_a_pair_cell_with_a_free_row_keeps_its_old_path():
    ing = _FakeIng(free=[2])
    io = _io(ing)
    io.begin_job(7)
    io.land_run(_peer(), [(0, 0, 4, 11)])
    assert ing.calls[0][2].get("slot") == 2 and "stage" not in ing.calls[0][2] and io.stats["pair_rows"] == 1 and io.stats["staged"] == 0


def test_without_the_buffer_the_pair_cell_is_refused_as_before(monkeypatch):
    for ing, why in ((_FakeIng(free=[], supported=False), "unsupported arena"), (_FakeIng(free=[]), "switch off")):
        if why == "switch off":
            monkeypatch.setenv("FLLIPER_FORMHP_V100_STAGE", "0")
        io = _io(ing)
        io.begin_job(7)
        with pytest.raises(ar.ArenaRefused, match="pair job without a free row"):
            io.land_run(_peer(), [(0, 0, 4, 11)])
        assert not ing.calls, why
    monkeypatch.delenv("FLLIPER_FORMHP_V100_STAGE")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_INPLACE", "0")                            # the in-place switch takes the buffer with it
    assert ar.stage_on() is False


def test_a_non_pair_cell_without_a_free_row_is_still_refused_by_name():
    ing = _FakeIng(free=[])
    io = _io(ing)
    io.begin_job(7)
    with pytest.raises(ar.ArenaRefused, match="no spare row"):
        io.land_run(_peer(pair=()), [(0, 0, 4, 11)])
    assert not ing.calls


def test_the_buffer_is_bounded_by_the_cards_staging_room():
    ing = _FakeIng(free=[], room_each=1000)
    io = _io(ing)
    io.begin_job(7)
    peer = _peer(pair=((0, 4), (1, 5), (2, 6)), room=1500)                          # room for one buffer ... and the staged one is NOT counted again (out of the free VRAM already)
    io.land_run(peer, [(0, 0, 4, 11)])
    io.land_run(peer, [(0, 1, 5, 12)])
    assert len(ing.staged) == 2
    with pytest.raises(ar.ArenaRefused, match="staging room"):
        io.land_run(_peer(pair=((0, 4), (1, 5), (2, 6)), room=500), [(0, 2, 6, 13)])                                # the room is below ONE buffer: the named refusal
    assert len(ing.staged) == 2


def test_the_commit_of_the_staged_hands_the_leaving_set_to_the_ingest_and_names_a_refusal():
    ing = _FakeIng()
    io = _io(ing)
    peer = _peer()
    assert io.commit_staged(peer, [(0, 4, 11)], 7) == 123
    assert ing.committed == [([(0, 4, 11)], {(0, 9)})]

    def boom(items, leaving=None, *, stream=None, round_stream=None):
        raise ar.V100IngestError("home 11 holds expert 9, which does not leave")

    ing.commit_staged = boom
    with pytest.raises(ar.ArenaRefused, match="COMMIT layer 0 expert 4"):
        io.commit_staged(peer, [(0, 4, 11)], 7)


# ------------------------------------------------------------------------------------------------------------- PeerSwapData.commit with the arena hook
class _HookIO:
    def __init__(self, staged):
        self.staged, self.got = set(staged), []

    def landing_device(self, layer):
        return torch.device("cpu")

    def has_staged(self, layer, expert):
        return (int(layer), int(expert)) in self.staged

    def commit_staged(self, peer, items, job):
        self.got.append((list(items), set(peer.leaving or ()), int(job)))
        return 4096


def test_the_peer_commit_hands_the_staged_experts_to_the_arena_hook(nv):
    from flliper.srt import formhp_construct as fc
    from test_formhp_construct_nvfp4_wp11b import _clone_marlin

    boot, _src, gpu, _cpu = nv
    arenas = fc.MarlinArenas({l: _clone_marlin(b) for l, b in gpu[TIER_PEER1].blocks.items()})
    codec = sc.MarlinPayloadCodec.from_block(arenas.blocks[0])
    mb = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, 4), dtype=torch.uint8), codec, 4)
    tm = boot.tier_map()
    tier_of = tm.tier_of.numpy()
    inc = [e for e in range(tier_of.shape[1]) if int(tier_of[0, e]) == TIER_HOST][0]
    mine = [e for e in range(tier_of.shape[1]) if int(tier_of[0, e]) == TIER_PEER1][0]
    home = int(tm.slot_of[0, mine])
    io = _HookIO({(0, inc)})
    data = sc.PeerSwapData(mb, arenas, TIER_PEER1, 0, tm, arena_io=io)
    data.leaving = {(0, mine)}
    mb.invalidate(0, sc.DOWN, 0, 1)                                                  # no DOWN row: the bytes are in the hook's buffer
    data.commit(np.asarray([(0, inc, TIER_PEER1, home, -1)], np.int32), 11)
    assert io.got == [([(0, inc, home)], {(0, mine)}, 11)]                           # (layer, expert, home) + the experts that leave + the job
    assert data.stats["staged_commit"] == 1
    assert data.stage_room_bytes() is None                                           # a CPU device: no room bound


# ------------------------------------------------------------------------------------------------------------- the host: no spare asked of a V100
def _world_driver(ext=True):
    from flliper.srt.layers.moe.formhp_swaps import TierTables, build_pair_ops
    from flliper.srt.layers.moe.expert_heat_migration import TieredSwap

    L, E = 1, 6
    tier_of = np.zeros((L, E), np.int32)
    slot_of = np.tile(np.arange(E, dtype=np.int32), (L, 1))
    cpu_row = np.full((L, E), -1, np.int32)
    tier_of[0, 3:] = T4                         # experts 3..5 on the x16 (slots 3..5), 0..2 on the 5090
    tabs = TierTables(tier_of, slot_of, cpu_row)
    sw = TieredSwap(promote=4, demote=1, promote_from=T4, demote_from=TIER_HOST, gain=5.0)
    prog = build_pair_ops(tabs, 0, sw, 1)
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.executor = types.SimpleNamespace(tables=tabs)
    d.seat_of_tier = {T4: 2}
    d.external_seats = frozenset({2}) if ext else frozenset()
    d._spares = lambda l, tier, taken=None: [9] if int(tier) == TIER_HOST else []      # the 5090 has a spare home, the V100 none
    d.lent_code_override = 99
    return d, prog


def test_the_flip_remap_leaves_a_v100_arrival_on_its_vacated_home_when_it_has_no_spare(monkeypatch):
    d, prog = _world_driver()
    out = sc.CascadeSwapDriver._remap_flip(d, [prog])
    assert out is not None
    _progs, new, _zero = out
    assert new[(0, 4)] == (TIER_HOST, 9)                                             # the 5090 arrival takes its spare (spares first)
    assert new[(0, 1)] == (T4, int(prog.new_demote[1]))                              # ... stays on the home expert 4 vacates: no spare, the peer stages it
    assert sc._STAGE_REMAP["v100"] >= 1
    sc.CascadeSwapDriver._check_flip(d, sc.net_moves(d.executor.tables, out[0]))     # and the build's gate accepts it (a vacated home, not an overwrite)
    monkeypatch.setenv("FLLIPER_FORMHP_V100_STAGE", "0")                             # the contract before: no spare on the V100 = no flip form
    assert sc.CascadeSwapDriver._remap_flip(d, [prog]) is None


def test_no_external_seat_no_inplace_remap():
    d, prog = _world_driver(ext=False)
    assert sc.CascadeSwapDriver._remap_flip(d, [prog]) is None


def test_the_take_check_asks_a_v100_for_no_free_slot_with_the_buffer(monkeypatch):
    import test_formhp_v100_bpfix_1106 as bp

    name = "full_v100_hot"
    ex = bp._world(name)
    d = bp._driver(name, ex)
    res = sc.CascadeSwapDriver._plan_compute(d, False)
    chosen = res[0]
    assert any({int(p.swap.promote_from), int(p.swap.demote_from)} & {4, 5} for p in chosen)
    L = len(ex.tables.tier_of)
    d._spare_counts = lambda tier, cap=None: np.zeros(L, np.int64)                   # no free local slot of a V100 tier anywhere now
    monkeypatch.setenv("FLLIPER_FORMHP_V100_STAGE", "0")
    assert isinstance(sc.CascadeSwapDriver._pair_take_check(d, chosen), str)         # the old rule: a late plan INTO a V100 tier needs a free slot
    monkeypatch.delenv("FLLIPER_FORMHP_V100_STAGE")
    assert sc.CascadeSwapDriver._pair_take_check(d, chosen) is None                  # the buffer: none asked


# ------------------------------------------------------------------------------------------------------------- NS5B5: review B1 (a COMMIT never stages), A2, A3, A6
def _marlin_peer(nv):
    from flliper.srt import formhp_construct as fc
    from test_formhp_construct_nvfp4_wp11b import _clone_marlin

    boot, _src, gpu, _cpu = nv
    arenas = fc.MarlinArenas({l: _clone_marlin(b) for l, b in gpu[TIER_PEER1].blocks.items()})
    codec = sc.MarlinPayloadCodec.from_block(arenas.blocks[0])
    mb = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, 4), dtype=torch.uint8), codec, 4)
    tm = boot.tier_map()
    data = sc.PeerSwapData(mb, arenas, TIER_PEER1, 0, tm)
    tier_of = tm.tier_of.numpy()
    mine = [e for e in range(tier_of.shape[1]) if int(tier_of[0, e]) == TIER_PEER1][0]
    inc = [e for e in range(tier_of.shape[1]) if int(tier_of[0, e]) == TIER_HOST][0]
    host_blk = gpu[TIER_HOST].blocks[0]
    home = int(tm.slot_of[0, mine])
    return data, arenas, mb, tm, inc, home, host_blk


def _home_is_new(arenas, host_blk, tm, inc, home):
    return all(torch.equal(sc._bytes2d(getattr(arenas.blocks[0], f))[home], sc._bytes2d(getattr(host_blk, f))[int(tm.slot_of[0, inc])]) for f in sc.MARLIN_FIELDS)


def test_b1_a_room_refused_land_then_the_commit_writes_the_home_it_never_stages(nv, monkeypatch):
    """Review B1 (i): the 3080 refuses the LAND (staging room), ``pair_cells`` stays set; the host (no external seats: ``_nack_drop`` used to return False) goes on to the COMMIT -- whose landing
    ``_copy_in`` -> ``io.land_run`` then STAGED the cell (writing nothing) while the table switched: the home kept the LEAVING expert's bytes (silently wrong weights)."""
    data, arenas, mb, tm, inc, home, host_blk = _marlin_peer(nv)
    mb.put_block_run(0, sc.DOWN, 0, 7, 0, [inc], host_blk, [int(tm.slot_of[0, inc])])
    monkeypatch.setattr(sc, "staging_room_bytes", lambda dev: int(mb.stride) // 2)
    with pytest.raises(sc.FormhpControlError, match="staging room"):
        data.land(np.asarray([(0, inc, TIER_PEER1, home, 0)], np.int32), 7)
    assert data.pair_cells == {(0, inc)} and not data._pstage                    # the trap: a stale pair cell, nothing staged
    assert not _home_is_new(arenas, host_blk, tm, inc, home)
    monkeypatch.undo()
    data.commit(np.asarray([(0, inc, TIER_PEER1, home, -1)], np.int32), 7)
    assert _home_is_new(arenas, host_blk, tm, inc, home)                         # the COMMIT landed the bytes in the home (the old inline path)
    assert not data.pair_cells and data.stats.get("staged_commit", 0) == 0


def test_b1_a_stale_pair_cell_of_a_dropped_job_does_not_turn_the_next_commit_into_a_stage(nv):
    """Review B1 (ii): ``pair_cells`` of job 7's LAND, job 7 dropped; job 9 COMMITs without a LAND -- the home must be written."""
    data, arenas, mb, tm, inc, home, host_blk = _marlin_peer(nv)
    data.pair_cells = {(0, inc)}                                                 # left behind by job 7
    mb.put_block_run(0, sc.DOWN, 0, 9, 0, [inc], host_blk, [int(tm.slot_of[0, inc])])
    data.commit(np.asarray([(0, inc, TIER_PEER1, home, -1)], np.int32), 9)
    assert _home_is_new(arenas, host_blk, tm, inc, home) and not data.pair_cells


class _Ctl:
    def __init__(self, nacks):
        self.nacks = list(nacks)

    def take_nacks(self, job=None):
        got = [n for n in self.nacks if int(n["job"]) == int(job)] if job is not None else list(self.nacks)
        self.nacks = [n for n in self.nacks if int(n["job"]) != int(job)] if job is not None else []
        return got

    def verify(self, block=False):
        return None


def _nack(held, seat=0, job=7):
    return {"job": job, "seat": seat, "peer": "peer1", "layer": 3, "expert": 9, "capacity": 0, "held": held}


def _drv_nack(nacks):
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.external_seats = ()
    d.control = _Ctl(nacks)
    d.skips = {}
    d.job, d.state, d._in_commit, d._cancel = object(), d.STAGING_UP, True, True
    d.seat_of_tier = {1: 0, 2: 1}
    d.executor = types.SimpleNamespace(cfg=None)
    return d


def test_b1_a_stage_nack_of_a_3080_drops_the_job_without_external_seats_and_holds_nothing():
    """Review B1 (iii) + A2: no external seats, a NACK of seat 0 with the stage word: the job is DROPPED (never on to a COMMIT), no ``v100_hold``, the pair cap is halved."""
    d = _drv_nack([_nack(sc.LAND_STAGE_NACK)])
    job = types.SimpleNamespace(id=7, programs=[1, 2, 3, 4, 5, 6, 7, 8], moves=[])
    assert sc.CascadeSwapDriver._nack_drop(d, job, "LAND") is True
    assert d.job is None and d.state == d.IDLE and d._in_commit is False
    assert d._stage_cap_dyn == 4 and d.skips["land_stage_nack"] == 1
    assert not getattr(d.executor, "v100_hold", None)                            # a refusal of SIZE: no (layer, tier) held for 30 s
    job2 = types.SimpleNamespace(id=8, programs=[1, 2, 3, 4, 5, 6, 7, 8], moves=[])
    d.control = _Ctl([_nack(sc.LAND_STAGE_NACK, job=8)])
    d.job, d.state = object(), d.STAGING_UP
    assert sc.CascadeSwapDriver._nack_drop(d, job2, "LAND") is True and d._stage_cap_dyn == 2   # a second one halves again, never below 1


def test_a_nack_of_another_kind_without_external_seats_is_left_alone():
    d = _drv_nack([_nack(5)])
    assert sc.CascadeSwapDriver._nack_drop(d, types.SimpleNamespace(id=7, programs=[], moves=[]), "LAND") is False
    assert d.job is not None and len(d.control.nacks) == 1                       # not ours: it stays for the V100 logic


def test_a2_the_lowered_pair_cap_bounds_the_non_flip_plan_and_a_v100_refusal_carries_the_stage_word():
    import test_formhp_nospare_inplace_1113 as ip

    res_full, _e, _d = ip._plan("small_flip", flip=False, inplace=False, spares=10_000)
    n_full = len(res_full[0])
    assert n_full > 2
    ex = ip._world("small_flip")
    d = ip._driver("small_flip", ex)
    L = len(ex.tables.tier_of)
    d.settings = types.SimpleNamespace(flip=False, idle_push=False)
    d._flip_hint, d._inplace_hint = False, False
    d._spare_counts = lambda tier, cap=None: np.full(L, 10_000, np.int64)
    d._stage_cap_dyn = 2
    res = sc.CascadeSwapDriver._plan_compute(d, False)
    assert len(res[0]) == 2 and res[0].inplace_form is False                      # the plain non-flip plan under a lowered cap
    # the V100's own room refusal: its NACK word
    ing = _FakeIng(free=[], room_each=1000)
    io = _io(ing)
    io.begin_job(7)
    with pytest.raises(ar.ArenaRefused) as ei:
        io.land_run(_peer(room=500), [(0, 0, 4, 11)])
    assert ei.value.detail == (0, 4, 0, ar.STAGE_NACK) and ar.STAGE_NACK == sc.LAND_STAGE_NACK


def test_a3_the_room_is_not_counted_twice_marlin_and_v100(nv, monkeypatch):
    data, arenas, mb, tm, inc, home, host_blk = _marlin_peer(nv)
    mb.put_block_run(0, sc.DOWN, 0, 7, 0, [inc], host_blk, [int(tm.slot_of[0, inc])])
    data._pstage_bytes = 10 * int(mb.stride)                                     # what is staged already: out of the free VRAM ``room`` is read from
    monkeypatch.setattr(sc, "staging_room_bytes", lambda dev: 2 * int(mb.stride))
    data.land(np.asarray([(0, inc, TIER_PEER1, home, 0)], np.int32), 7)           # before: held + asked > room -> refused (a double count)
    assert (7, 0, inc) in data._pstage
    ing = _FakeIng(free=[], room_each=1000)                                      # the V100's: staged_bytes() is not added either
    ing.staged = {(0, k): None for k in range(5)}
    io = _io(ing)
    io.begin_job(7)
    io.land_run(_peer(room=1500), [(0, 0, 4, 11)])
    assert "stage" in ing.calls[-1][2]


def test_a3_the_pair_cap_comes_from_the_hauptverteiler_and_the_configured_ceiling_only_stands_in(monkeypatch):
    vh = types.SimpleNamespace(boss_on=lambda: True, BOSS=types.SimpleNamespace(live_cap_mib=lambda card: {1: 300.0, 2: 120.0}.get(int(card))))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_vram_haus", vh)
    d = types.SimpleNamespace(mailbox=types.SimpleNamespace(stride=2 << 20), seat_of_tier={1: 0, 2: 1}, executor=types.SimpleNamespace(cfg=None))
    assert sc._hv_stage_cap_pairs(d) == 60 and sc.pair_inplace_stage_cap(d) == 60   # min over the cards: 120 MiB free less floor / 2 MiB per expert
    d._stage_cap_dyn = 5
    assert sc.pair_inplace_stage_cap(d) == 5                                      # a LAND_STAGE_NACK lowered it
    vh.BOSS.live_cap_mib = lambda card: None                                      # nothing readable: the configured ceiling (96 MiB / 2 MiB = 48) stands in
    d._stage_cap_dyn = None
    assert sc._hv_stage_cap_pairs(d) is None and sc.pair_inplace_stage_cap(d) == 48


def test_a_land_that_dies_midway_gives_its_staged_rows_back_at_once(nv, monkeypatch):
    data, arenas, mb, tm, inc, home, host_blk = _marlin_peer(nv)
    mb.put_block_run(0, sc.DOWN, 0, 7, 0, [inc], host_blk, [int(tm.slot_of[0, inc])])
    orig = data.stage_pairs

    def stage_then_die(items):
        orig(items)
        assert data._pstage                                                      # staged ...
        raise RuntimeError("the LAND died after the stage")

    monkeypatch.setattr(data, "stage_pairs", stage_then_die)
    with pytest.raises(RuntimeError, match="died"):
        data.land(np.asarray([(0, inc, TIER_PEER1, home, 0)], np.int32), 7)
    assert not data._pstage and data._pstage_bytes == 0                           # ... and given back by the abort, not at the next commit


def test_a6_v2v_asks_the_source_up_share_before_the_destination_down_share(monkeypatch):
    import test_formhp_nocpu_1108 as N

    monkeypatch.setattr(sc, "_ring_room_wanted", lambda drv: True)
    have = {0: [2, 2], N.TH3080: [2, 2], N.T4: [0, 2], N.T5: [5, 5]}
    d = N._relay_world(have)
    d._cpu_row_for = lambda l, e, taken: (500 + e, False)
    fills = []
    mv = sc.CascadeSwapDriver._ring_moves(d, lambda seat: False, lambda seat: True, lambda seat: fills.append(seat) or True)
    assert not fills                                                              # the UP share refused: no DOWN item was counted for a park that cannot happen (a phantom)
    assert not [m for m in mv if m[2] == N.T4 and m[4] == N.T5]
    # a UP counted for a park that found no destination is given back
    used = {"up": 0}

    def up(seat):
        used["up"] += 1
        return True

    up.undo = lambda seat: used.__setitem__("up", used["up"] - 1)
    have2 = {0: [2, 2], N.TH3080: [2, 2], N.T4: [0, 2], N.T5: [2, 2]}            # the x4 has nothing above its seed: no destination
    d2 = N._relay_world(have2)
    d2._cpu_row_for = lambda l, e, taken: (500 + e, False)
    mv2 = sc.CascadeSwapDriver._ring_moves(d2, up, lambda seat: True, lambda seat: True)
    assert used["up"] == len(mv2)                                                 # one UP per move that happens (the CPU parks): no phantom UP left from the v2v attempts


def test_source_pins():
    import inspect

    src = inspect.getsource(sc)
    assert "def v100_stage_on" in src and "if dst in ext_tiers and v100_stage_on():" in src and "_STAGE_REMAP" in src
    peer = open(os.path.join(os.path.dirname(sc.__file__), "formhp_v100_peer.py")).read()
    assert "self.data.leaving = set(outgoing)" in peer and "self.data.leaving = None" in peer
    a = inspect.getsource(ar)
    assert "STAGE = -2" in a and "def commit_staged" in a and "FLLIPER_FORMHP_V100_STAGE" in a
    assert "def _stage_nack_apply" in src and "LAND_STAGE_NACK" in src and "self.pair_cells = set()" in src and "def _hv_stage_cap_pairs" in src
    assert "admit_peer.undo" in src and "_stage_cap_dyn" in src and "land_h2d_inline" in src


# ------------------------------------------------------------------------------------------------------------- NS6B5: review N1 (stream order), N2 (room per run), A4 (CUDA events)
class _Stream:
    """A stream double that logs its own waits."""

    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append(("wait_stream", self.name, other.name))

    def wait_event(self, ev):
        self.log.append(("wait_event", self.name, ev.name))


class _Ev:
    n = 0

    def __init__(self, log):
        _Ev.n += 1
        self.name = f"ev{_Ev.n}"
        self.log = log
        self.t = 0.0

    def record(self, stream):
        self.log.append(("record", self.name, stream.name))

    def synchronize(self):
        self.log.append(("sync", self.name))

    def elapsed_time(self, other):
        return 2.5


def _stream_ing(monkeypatch, log):
    import contextlib

    ing = _ing()
    ing._event_factory = lambda: _Ev(log)
    monkeypatch.setattr(ar.V100Ingest, "_stage_cm", staticmethod(lambda st: contextlib.nullcontext()))
    ing._g2l_store = lambda L, e, val, stream: log.append(("g2l_store", L, e, val))
    return ing


def test_n1_the_staged_copy_waits_for_the_rounds_before_it_writes_and_the_rounds_wait_for_it_after(monkeypatch):
    log = []
    ing = _stream_ing(monkeypatch, log)
    swap, rounds = _Stream("swap", log), _Stream("rounds", log)
    ing.ingest_native(0, 5, {}, stage=(ing.alloc_stage_view(1), 0, 7))
    ing.commit_staged([(0, 5, 1)], leaving={(0, 11)}, stream=swap, round_stream=rounds)
    kinds = [x[0] for x in log]
    i_wait, i_store, i_end, i_rw = kinds.index("wait_stream"), kinds.index("g2l_store"), [i for i, x in enumerate(log) if x[0] == "record"][-1], kinds.index("wait_event")
    assert log[i_wait] == ("wait_stream", "swap", "rounds")                       # the swap stream waits for every round launched so far ...
    assert i_wait < i_store < i_end < i_rw                                         # ... BEFORE the g2l store / the overwrite, and the round stream waits for the copy's end event AFTER it
    assert log[i_rw][1] == "rounds" and log[i_rw][2] == log[i_end][1]              # the event it waits for is the one recorded on the swap stream after the copy
    assert log[i_end][2] == "swap"
    assert ing.last_events is not None and len(ing.last_events) == 2


def test_n1_without_a_round_stream_the_cards_current_stream_is_not_invented_on_cpu_and_the_copy_still_runs(monkeypatch):
    log = []
    ing = _stream_ing(monkeypatch, log)
    swap = _Stream("swap", log)
    ing.ingest_native(0, 5, {}, stage=(ing.alloc_stage_view(1), 0, 7))
    assert ing.commit_staged([(0, 5, 1)], leaving={(0, 11)}, stream=swap) > 0      # CPU device: no current cuda stream to wait for
    assert not [x for x in log if x[0] in ("wait_stream", "wait_event")]


def test_n1_the_arena_hook_hands_the_peers_round_stream_to_the_ingest():
    ing = _FakeIng()
    io = _io(ing)
    rounds = object()
    io.commit_staged(types.SimpleNamespace(leaving={(0, 9)}, round_stream=rounds), [(0, 4, 11)], 7)
    assert ing.round_stream_seen is rounds
    import inspect

    import pathlib

    src = (pathlib.Path(sc.__file__).parent / "formhp_v100_peer.py").read_text()   # (the peer module needs the V100 stack: read the source)
    assert "self.data.round_stream = self.stream" in src and src.count("self.data.round_stream = None") == 2   # set before the COMMIT, cleared after it and in the except


def test_n2_the_room_is_read_per_run_so_the_earlier_runs_of_a_land_count(nv, monkeypatch):
    from flliper.srt.formhp_placement import TIER_PEER1
    from test_formhp_nospare_inplace_1113 import _peer as _marlin

    data, arenas, mb, tm, inc, home, host_blk, _boot = _marlin(nv)
    stride = int(mb.stride)
    reads = []

    def room(dev):
        reads.append(1)
        return 3 * stride if len(reads) == 1 else stride      # the live free shrinks by what run 1 staged

    monkeypatch.setattr(sc, "staging_room_bytes", room)
    monkeypatch.setattr(sc, "_staged", lambda dev: True)
    mb.run_to_device = lambda seat, d, k, n, dev: (torch.zeros((n, 8), dtype=torch.uint8), n * stride)   # any k: the room is the point, not the slots
    data._cur_job = 7
    items = [(0, 0, 1, home), (1, 0, 2, home + 1), (5, 0, 3, home + 2), (6, 0, 4, home + 3)]   # two runs of consecutive k: (0, 1) and (5, 6), 2 rows each
    with pytest.raises(sc.SwapRefused, match="staging room") as ei:
        data.stage_pairs(items)
    assert ei.value.detail[2] == 3 and ei.value.detail[3] == sc.LAND_STAGE_NACK   # NS9B5: the NACK says what this card fits: 2 pairs staged by run 1 + the 1 the room still holds
    assert len(reads) == 2                                                          # once per run (a single read let the second run through on the stale 3 rows)


def test_a4_the_d2d_ms_comes_from_the_cuda_events_and_falls_back_to_the_wall_clock():
    log = []
    assert sc._events_ms([[_Ev(log), _Ev(log)], [_Ev(log), _Ev(log)]]) == 5.0       # two copies: 2.5 + 2.5, the end events waited on
    assert [x for x in log if x[0] == "sync"]
    assert sc._events_ms([]) is None and sc._events_ms([[None, None]]) is None       # no events: the caller keeps the wall clock

    class _Bad:
        def synchronize(self):
            raise RuntimeError("no device")

    assert sc._events_ms([[_Bad(), _Bad()]]) is None                                # an instrument never raises
    import inspect

    src = inspect.getsource(sc.PeerSwapData.commit)
    assert "d2d_ms = _events_ms(ev_pairs)" in src and "last_events" in src and "e0_.record()" in src   # 3080 and V100 both feed it
