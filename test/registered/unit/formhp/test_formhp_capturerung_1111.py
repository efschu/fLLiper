"""formhp-capturerung-1111 (boot 092534, image int11, NF_FORMB_SEATS=32, OOM at the graph capture): the decode graph capture maps the growth-zone pairs PER RUNG and only the pairs the rung's
rows index, never every pair of the card at once. No GPU: the zone state and the map / unmap are fakes with a VRAM budget counted in hot pairs."""
from __future__ import annotations

import ast
import logging
import pathlib
import types

import pytest
import torch

from flliper.srt import formhp_capture_rung as CR
from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_statecache as S

MIB = 1 << 20
PAIRS = 15                         # 32 seats: the hot zone has 15 pairs above the floor (the boot's "30 pair ranges" = 15 hot + 15 track)
HOT_FIRST, HOT_IDS = 4, 30         # step 2: pair p = ids 4+2p, 5+2p
TRK_FIRST, TRK_IDS = 100, 15 * 8   # 8 track ids per pair
LADDER = (32, 28, 24, 20, 16, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1)


class World:
    """Fake zone state + a VRAM budget in hot pairs; records the peak of simultaneously mapped hot pairs and every open ledger scope."""

    def __init__(self, budget_pairs):
        self.budget = budget_pairs
        self.state = {"floor": 3, "zones": {
            "hot": {"first": HOT_FIRST, "ids": HOT_IDS, "pairs": [None] * PAIRS, "mapped": [False] * PAIRS, "kind": "dev"},
            "track": {"first": TRK_FIRST, "ids": TRK_IDS, "pairs": [None] * PAIRS, "mapped": [False] * PAIRS, "kind": "host"}}}
        self.peak = 0
        self.scopes = []
        self.log = []

    def hot_mapped(self):
        return sum(self.state["zones"]["hot"]["mapped"])

    def zone_map(self, name, pair, *, driver=None, zero=None):
        zn = self.state["zones"][name]
        if zn["mapped"][pair]:
            return 0
        if zn["kind"] == "dev" and self.hot_mapped() + 1 > self.budget:
            raise S.StateCacheError("FORMHP-STATECACHE: cuMemCreate(device 6 MiB) failed: CUresult 2 CUDA_ERROR_OUT_OF_MEMORY")
        zn["mapped"][pair] = True
        self.peak = max(self.peak, self.hot_mapped())
        self.log.append(("map", name, pair))
        return 216 * MIB if zn["kind"] == "dev" else 864 * MIB

    def zone_unmap(self, name, pair, *, driver=None):
        zn = self.state["zones"][name]
        if not zn["mapped"][pair]:
            return 0
        zn["mapped"][pair] = False
        self.log.append(("unmap", name, pair))
        return 216 * MIB if zn["kind"] == "dev" else 864 * MIB


@pytest.fixture
def world(monkeypatch):
    holder = {}

    def make(budget_pairs):
        w = World(budget_pairs)
        holder["w"] = w
        monkeypatch.setattr(S, "zone_state", lambda: w.state)
        monkeypatch.setattr(S, "zone_map", w.zone_map)
        monkeypatch.setattr(S, "zone_unmap", w.zone_unmap)
        monkeypatch.setattr(FS, "armed", lambda *a, **k: True)
        monkeypatch.setattr(FS, "_ledger_seat_verify", lambda *a, **k: None)
        monkeypatch.setattr(FS, "_ledger_capture", lambda n: w.scopes.append(int(n)))
        monkeypatch.setattr(FS, "_RT", None)
        monkeypatch.setitem(FS._RING, "streams", [])
        monkeypatch.setitem(FS._RING, "arenas", [])
        monkeypatch.delenv(CR.ENV, raising=False)
        return w

    return make


class Runner:
    """A decode runner stand-in: capture buffers (zeros as in runner_utils/buffers.py), the pool mapping, and a capture_one_shape that reads the ids its rows hold."""

    def __init__(self, world, rows=None, max_bs=32, mapping_shift=0):
        n = 64
        self.buffers = types.SimpleNamespace(req_pool_indices=torch.zeros(max_bs, dtype=torch.int64) if rows is None else torch.as_tensor(rows, dtype=torch.int64))
        mapping = torch.arange(n, dtype=torch.int64) + int(mapping_shift)
        mapping[0] = 0                      # the pad row is the floor id 0
        self.model_runner = types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(req_index_to_mamba_index_mapping=mapping, mamba_pool=object()))
        self.world = world
        self.captured = []

    def capture_one_shape(self, size, *a, **k):
        # the captured graph reads the ids of its rows: every one must sit on a mapped pair (an unmapped id would fault the card)
        ids = CR.ids_read_by_rung(self, size)
        for name, zn in self.world.state["zones"].items():
            for i in ids:
                p = CR.pair_of_id(zn, i)
                assert p is None or zn["mapped"][p], (size, name, i, p)
        self.captured.append(int(size))
        return "g%d" % size


def run_capture(runner):
    with CR.runner_capture(runner):
        for bs in LADDER:
            runner.capture_one_shape(bs, "fwd", None, None)


def test_1_a_32_seat_capture_with_scarce_free_vram_does_not_oom_and_holds_no_pair_open(world):
    w = world(budget_pairs=1)                      # room for ONE pair only (the boot had 67 MiB)
    r = Runner(w)
    run_capture(r)
    assert r.captured == list(LADDER)
    assert w.peak <= 1 and w.hot_mapped() == 0
    assert max(w.scopes + [0]) <= 1                # the open ledger scope never holds more than one pair
    assert not any(s for s in w.state["zones"]["track"]["mapped"])


def test_2_control_the_old_whole_runner_window_dies_on_the_same_budget(world):
    w = world(budget_pairs=1)
    with pytest.raises(S.StateCacheError, match="OUT_OF_MEMORY"):
        with FS.capture_window():
            pass
    assert w.hot_mapped() == 0                     # it gave back what it had mapped before it raised


def test_3_rows_that_index_hot_ids_get_exactly_their_pairs_for_that_rung_and_give_them_back(world):
    w = world(budget_pairs=PAIRS)
    r = Runner(w, rows=[0, 5, 6, 9], mapping_shift=0)   # rows -> ids {0,5,6,9} (identity mapping): hot ids 5,6,9 = pairs 0,1,2
    with CR.runner_capture(r):
        w.scopes.clear()
        with CR.rung_scope(r, 4):
            assert [i for i, m in enumerate(w.state["zones"]["hot"]["mapped"]) if m] == [0, 1, 2]
            assert w.hot_mapped() == 3
        assert w.hot_mapped() == 0
    assert w.scopes[0] == 3 and w.scopes[-1] == 0
    assert [e for e in w.log if e[0] == "unmap"] == [("unmap", "hot", 2), ("unmap", "hot", 1), ("unmap", "hot", 0)]


def test_4_a_rung_that_needs_more_pairs_than_the_card_has_fails_named_and_releases_its_pairs(world, caplog):
    w = world(budget_pairs=2)
    r = Runner(w, rows=[0, 5, 6, 9, 11], mapping_shift=0)   # ids 5,6,9,11 -> pairs 0,1,2,3
    with caplog.at_level(logging.ERROR, logger=CR.__name__):
        with pytest.raises(S.StateCacheError):
            with CR.rung_scope(r, 5):
                pass
    assert w.hot_mapped() == 0 and w.scopes[-1] == 0
    assert "map failed after 2 of 4 pair(s)" in "\n".join(x.getMessage() for x in caplog.records)


def test_5_a_hybrid_runner_whose_ids_cannot_be_read_stops_the_capture_named_and_maps_nothing(world, caplog):
    w = world(budget_pairs=PAIRS)
    r = types.SimpleNamespace(model_runner=types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(
        req_index_to_mamba_index_mapping=torch.arange(8), mamba_pool=object())))     # a hybrid pool but no capture buffers at all
    with caplog.at_level(logging.ERROR, logger=CR.__name__):
        with pytest.raises(CR.CaptureIdsUnreadable, match="unreadable"):
            with CR.rung_scope(r, 8):
                pass
    assert w.hot_mapped() == 0 and w.log == [] and w.scopes == [], "nothing was mapped, no scope was opened (no silent map-everything)"
    assert "runner=SimpleNamespace" in "\n".join(x.getMessage() for x in caplog.records)


def test_5b_the_draft_runner_with_a_plain_request_pool_reads_no_zone_maps_0_pairs_and_says_it_once(world, caplog):
    w = world(budget_pairs=0)                                   # not even one pair of room: a mapping would die
    r = Runner(w)
    r.model_runner = types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(size=64))      # the DFlash draft's ReqToTokenPool: no mamba mapping, no mamba_pool
    assert CR.has_hybrid_pool(r) is False and CR.ids_read_by_rung(r, 16) == []
    r.capture_one_shape = types.MethodType(lambda self, size, *a, **k: self.captured.append(int(size)), r)
    with caplog.at_level(logging.INFO, logger=CR.__name__):
        run_capture(r)
    assert r.captured == list(LADDER) and w.log == [] and w.hot_mapped() == 0 and max(w.scopes + [0]) == 0
    said = [x.getMessage() for x in caplog.records if "reads no zone" in x.getMessage()]
    assert len(said) == 1 and "Runner" in said[0] and "SimpleNamespace" in said[0]


def test_5c_ids_read_by_rung_agree_with_the_real_capture_metadata_of_the_mamba_backend():
    """The ids the graph is captured with are the backend's: MambaAttnBackendBase._capture_metadata, run on a fake pool, must read a subset of what ids_read_by_rung maps."""
    from flliper.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    mapping = torch.arange(64, dtype=torch.int64) + 3
    mapping[0] = 0
    pool = types.SimpleNamespace(req_index_to_mamba_index_mapping=mapping, mamba_pool=object(), get_mamba_indices=lambda idx: mapping[idx])
    bs = 6
    req_rows = torch.tensor([0, 0, 5, 7, 0, 0], dtype=torch.int64)     # what the capture buffer holds
    stub = types.SimpleNamespace(
        query_start_loc_list=[torch.zeros(bs + 1, dtype=torch.int32) for _ in range(bs)],
        cached_cuda_graph_decode_query_start_loc=torch.arange(bs + 1, dtype=torch.int32),
        req_to_token_pool=pool, state_indices_list=[torch.zeros(bs, dtype=torch.int32) for _ in range(bs)],
        replayssm_write_pos_list=None, replayssm_force_flush_list=None,
        _translate_mamba_indices=lambda m: m)
    md = MambaAttnBackendBase._capture_metadata(stub, bs, req_rows, ForwardMode.DECODE, None)
    used = {int(v) for v in md.mamba_cache_indices[:bs].tolist()}
    r = types.SimpleNamespace(buffers=types.SimpleNamespace(req_pool_indices=req_rows.clone()), model_runner=types.SimpleNamespace(req_to_token_pool=pool))
    assert used and used <= set(CR.ids_read_by_rung(r, bs)), (used, CR.ids_read_by_rung(r, bs))


def test_5d_the_rows_are_sliced_like_capture_prepare_through_the_buffer_registry():
    calls = []

    class Slot:
        def slice_for(self, bs, num_tokens):
            calls.append((bs, num_tokens))
            return torch.tensor([0, 0, 9, 0][:bs], dtype=torch.int64)

    reg = types.SimpleNamespace(has_slot=lambda n: n == "req_pool_indices", get_slot=lambda n: Slot())
    mapping = torch.arange(32, dtype=torch.int64)
    r = types.SimpleNamespace(buffer_registry=reg, num_tokens_per_bs=8, buffers=types.SimpleNamespace(req_pool_indices=torch.zeros(8, dtype=torch.int64)),
                              model_runner=types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(req_index_to_mamba_index_mapping=mapping, mamba_pool=object())))
    assert CR.ids_read_by_rung(r, 4) == [0, 9] and calls == [(4, 32)], "the registry slot with num_tokens = bs x num_tokens_per_bs, not the raw buffer"


def test_5e_an_instance_attribute_that_was_there_before_the_capture_is_put_back(world):
    w = world(budget_pairs=1)
    r = Runner(w)
    own = lambda size, *a, **k: "own"
    r.capture_one_shape = own
    with CR.runner_capture(r):
        assert r.capture_one_shape is not own
        assert r.capture_one_shape(4) == "own"
    assert r.__dict__["capture_one_shape"] is own


def test_6_the_rung_wrapper_is_removed_after_the_capture_and_the_ring_streams_are_reset_once(world):
    w = world(budget_pairs=1)
    r = Runner(w)
    resets = []
    FS._RING["streams"][:] = [types.SimpleNamespace(reset=lambda force=False, _n=i: resets.append(_n)) for i in range(3)]
    run_capture(r)
    assert "capture_one_shape" not in r.__dict__
    assert resets == [0, 1, 2]


def test_7_the_switch_off_uses_the_old_window(world, monkeypatch):
    w = world(budget_pairs=PAIRS)
    monkeypatch.setenv(CR.ENV, "0")
    r = Runner(w)
    with CR.runner_capture(r):
        assert w.hot_mapped() == PAIRS            # the old window mapped everything
    assert w.hot_mapped() == 0


def test_8_pair_of_id_is_the_zone_plan_geometry_for_32_seats():
    zp = FS.zone_plan(32, 3 * MIB, 2 * MIB, track_per_seat=4)
    assert zp is not None
    z = {"first": zp.a_floor + 1, "ids": zp.a_cap - zp.a_floor, "pairs": [None] * zp.pairs}
    t = {"first": zp.a_cap + 1, "ids": zp.track_ids, "pairs": [None] * zp.pairs}
    for p in range(zp.pairs):
        lo, hi = zp.hot_pair_ids(p)
        assert CR.pair_of_id(z, lo) == p and CR.pair_of_id(z, hi) == p
        tlo, thi = zp.track_pair_ids(p)
        assert CR.pair_of_id(t, tlo) == p and CR.pair_of_id(t, thi) == p
    assert CR.pair_of_id(z, zp.a_floor) is None and CR.pair_of_id(z, 0) is None


def test_9_the_decode_runner_enters_the_rung_window_not_the_whole_window_before_the_capture():
    root = pathlib.Path(__import__("flliper").__file__).parent / "srt"
    cap = [n for n in ast.walk(ast.parse((root / "model_executor/runner/decode_cuda_graph_runner.py").read_text()))
           if isinstance(n, ast.FunctionDef) and n.name == "capture"][0]
    txt = ast.unparse(cap)
    assert "runner_capture(self)" in txt and "capture_window()" not in txt
    assert txt.index("runner_capture(self)") < txt.index("_capture_unhooked()")


def test_10_the_ids_a_rung_reads_are_the_pad_row_mapping_and_the_track_buffer():
    r = types.SimpleNamespace(
        buffers=types.SimpleNamespace(req_pool_indices=torch.zeros(8, dtype=torch.int64), mamba_track_indices=torch.tensor([0, 0, 40, 41, 0, 0, 0, 0])),
        model_runner=types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(req_index_to_mamba_index_mapping=torch.tensor([0, 1, 2, 3]), mamba_pool=object())))
    assert CR.ids_read_by_rung(r, 4) == [0, 40, 41]
