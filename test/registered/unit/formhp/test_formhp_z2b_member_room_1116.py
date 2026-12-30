# SPDX-License-Identifier: Apache-2.0
"""formhp-z2b-1116 (Z2B1): PEER HEADROOM for any partner card.

The boots of 14.-16.11. (17 of 17 with a V100 world member) printed ``FORMHP-V100-ROOM OFF`` -- the room's reserve (free arena rows = the places a 5090 victim lands on before a CPU row)
was wired only for external partner PROCESSES -- and the member rank built its arena with ``spare=0``: 8 GB free on V100b, 0 free rows, 1200-2100 experts of the KV ladder on the CPU tier.
Now the headroom is a pure function of the plan (what the plan BOUGHT for a card less its fullest layer), the same on the host and on the card's rank, for every partner card; a card whose
arena is born full (Marlin 3080) answers 0: its arena, rows and cascade ``_caps`` are untouched (at run time the wired room also lists the 3080 homes as lend targets -- full, 0 free). Numbers of boot boot_weg2_..._1e433dd057_1116_062230 (plan slots 111/138/138/85/88, placed 111/138/138/85/40).

(1) the numbers: V100b 88 bought, fullest layer 42 -> 46; V100a 85 vs 96 -> 0; 3080a/b 138 vs 154 -> 0; 2208 homes pay the CPU peak of that boot (2138); never above the bought slots.
(2) host == rank: the same function on the same plan; env override; cut at the kernel's 128.
(3) the 3080s (Marlin) get 0 whatever the plan bought (named reason), their ``_caps`` are untouched by the wiring.
(4) host wiring without an external partner process: room tiers / v100_room / free homes / ON line; a boot with headroom 0 everywhere stays OFF, named; ROOM=0 keeps it OFF.
(5) the rank: ``finish_tier_modules`` passes the headroom as ``spare=`` and names it, with the predicted margin against the planning line; swaps off / ROOM=0 -> 0.
Mutants (run by hand, see the hand-back): armed gate back to external_peers only; spare=0 hard-wired; the 3080 exempt-list removed.
"""
from __future__ import annotations

import logging
import os
import sys
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flliper.srt import formhp_card_profile as cp  # noqa: E402
from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt.formhp_placement import PlacementTables, TIER_HOST, TIER_PEER1, TIER_PEER2, peer_tier  # noqa: E402

# per-layer counts of the log's FORMHP-PLAN layer-slots peer1 (3080a) / peer3 (V100a, rank 3, seat 2) / peer4 (V100b, rank 4, seat 3)
C_3080 = [125, 139, 136, 154, 131, 147, 138, 139, 141, 136, 141, 134, 135, 138, 147, 136, 141, 136, 135, 138, 129, 137, 140, 135, 133, 135, 132, 140, 135, 136, 129, 139, 138, 136, 140, 137, 144, 138, 143, 142, 133, 145, 142, 143, 145, 146, 143, 144]
C_V100A = [77, 87, 83, 96, 81, 91, 86, 86, 87, 84, 88, 83, 83, 85, 91, 85, 88, 83, 84, 86, 79, 85, 87, 83, 83, 83, 81, 87, 85, 84, 80, 85, 85, 86, 86, 85, 89, 85, 89, 88, 82, 89, 89, 88, 90, 90, 89, 89]
C_V100B = [34, 38, 36, 42, 36, 39, 38, 37, 39, 36, 39, 36, 36, 38, 39, 38, 38, 36, 37, 38, 34, 38, 37, 37, 36, 37, 35, 38, 37, 37, 35, 37, 37, 38, 37, 38, 39, 37, 39, 38, 36, 39, 39, 38, 40, 39, 39, 39]
PLAN_SLOTS = (111, 138, 138, 85, 88)       # FORMHP-PLAN rank 0..4 "-> N slots" (the solver's bought slots; fill_external placed 85 / 40 of the V100s)
T_3080A, T_3080B, T_V100A, T_V100B = TIER_PEER1, TIER_PEER2, peer_tier(2), peer_tier(3)   # 1, 2, 4, 5
CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;"
         "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:11:00.0")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FORMHP_V100_ROOM", "FLLIPER_FORMHP_V100_SPARE_SLOTS", "FLLIPER_FORMHP_V100_MEMBER_SWAPS", "FLLIPER_FORMHP_EXTERNAL_PEERS", "FLLIPER_FOREIGN_RANKS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_CARDS", CARDS)
    fc.reset_join_static()
    vr.reset_for_tests()
    fc.set_process_profile(None)
    fc.set_process_boot(None)
    fc._ONECAT.clear()
    yield
    fc.reset_join_static()
    fc.set_process_profile(None)
    fc.set_process_boot(None)
    fc._ONECAT.clear()


def _cards():
    return topo.peer_cards_from_env(4)


def _tables(counts, E=512):
    """``counts`` = {tier: per-layer counts}; slots 0..n-1 per tier (the arena-row rule), the rest on the host."""
    L = len(next(iter(counts.values())))
    tier_of = np.full((L, E), TIER_HOST, dtype=np.uint8)
    slot_of = np.full((L, E), -1, dtype=np.int16)
    cpu_row = np.full((L, E), -1, dtype=np.int32)
    for l in range(L):
        e = 0
        for t, c in counts.items():
            for k in range(c[l]):
                tier_of[l, e], slot_of[l, e] = t, k
                e += 1
        for k, x in enumerate(range(e, E)):
            slot_of[l, x] = k
    return PlacementTables(tier_of, slot_of, cpu_row, {TIER_HOST: 1, **{t: max(c) for t, c in counts.items()}}, "test")


def _boot(counts=None, slots=PLAN_SLOTS, override=None):
    counts = counts or {T_3080A: C_3080, T_3080B: C_3080, T_V100A: C_V100A, T_V100B: C_V100B}
    return types.SimpleNamespace(tables=_tables(counts), plan=types.SimpleNamespace(slots=tuple(slots)),
                                 inputs=types.SimpleNamespace(model_dir="/ckpt", capacity_override=override, budgets_mib=(32607, 20480, 20480, 16144, 16144)))


# ------------------------------------------------------------------------------------------------------------------------ (1) the numbers
def test_peer_headroom_with_the_real_boot_numbers():
    """formhp-z2r4-1116: LAYER-WISE headroom = the bought slots less THAT layer's own experts (was: less the fullest layer's, a uniform number)."""
    assert vr.peer_headroom_layers(88, C_V100B) == [88 - n for n in C_V100B]
    va = vr.peer_headroom_layers(85, C_V100A)
    assert va == [max(0, 85 - n) for n in C_V100A] and va[3] == 0 and va[0] == 8 and sum(va) > 0, "V100a: layer 3 holds 96 against 85 bought, layer 0 holds 77: it has 8 free homes"
    spare, per, note = fc.peer_headroom_for(_boot(), _cards())
    assert spare == {0: 0, 1: 0, 2: 8, 3: 54}, "the reported headroom is the largest layer's (v100a: layer 0 holds 77 of 85 bought)"
    assert per[T_V100B] == [88 - n for n in C_V100B] and per[T_V100A] == va and per[T_3080A] == [0] * 48
    assert sum(per[T_V100B]) == 88 * 48 - sum(C_V100B) >= 2138, "the free homes of V100b pay the largest CPU stock the 06:22 boot showed in a decode"
    assert all(n + s <= PLAN_SLOTS[4] for n, s in zip(C_V100B, per[T_V100B])), "no layer of the arena is above the slots the plan bought"
    assert all(n + s <= max(PLAN_SLOTS[3], n) for n, s in zip(C_V100A, per[T_V100A]))
    # named, never silent: every card with its numbers
    assert "seat3: headroom=" in note and "layer-wise" in note
    assert "seat0: headroom=0 reason=card full" in note or "seat0: headroom=0" in note
    assert vr.RESERVE["src"] == "peer-headroom"


def test_cut_and_env():
    assert vr.peer_headroom_layers(88, C_V100B, env={"FLLIPER_FORMHP_V100_SPARE_SLOTS": "10"}) == [10] * 48
    assert vr.peer_headroom_layers(88, C_V100B, env={"FLLIPER_FORMHP_V100_SPARE_SLOTS": "500"}) == [128 - n for n in C_V100B]
    assert vr.peer_headroom_layers(500, C_V100B) == [128 - n for n in C_V100B], "cut at the kernel's 128 per layer"
    assert vr.peer_headroom(88, C_V100B, env={"FLLIPER_FORMHP_V100_SPARE_SLOTS": "10"}) == 10
    assert vr.peer_headroom(88, C_V100B, env={"FLLIPER_FORMHP_V100_SPARE_SLOTS": "500"}) == 128 - 42
    assert vr.peer_headroom(500, C_V100B) == 128 - 42, "cut at the kernel's 128 per layer"
    assert vr.peer_headroom(30, C_V100B) == 0, "bought below the fullest layer"


# ------------------------------------------------------------------------------------------------------------------------ (2) host == rank
def test_host_and_rank_compute_the_same_number_from_the_plan():
    host = fc.peer_headroom_for(_boot(), _cards())                 # every seat
    rank4 = fc.peer_headroom_for(_boot(), _cards(), [3])           # the rank asks for itself only
    assert host[0][3] == rank4[0][3] == 54 and host[1][T_V100B] == rank4[1][T_V100B]
    rank3 = fc.peer_headroom_for(_boot(), _cards(), [2])
    assert host[1][T_V100A] == rank3[1][T_V100A] and sum(rank3[1][T_V100A]) > 0, "V100a (layer-wise) agrees on both sides"
    assert fc.peer_headroom_for(_boot(override=(111, 138, 138, 85, 40)), _cards())[0][3] == 0, "overridden slot counts bought exactly what they placed"


# ------------------------------------------------------------------------------------------------------------------------ (3) the 3080s are untouched
def test_a_marlin_card_gets_zero_whatever_the_plan_bought():
    big = _boot(slots=(111, 400, 400, 85, 88))                      # a hypothetical plan that bought 400 slots for the 3080s
    spare, per, note = fc.peer_headroom_for(big, _cards())
    assert spare[0] == spare[1] == 0 and per[T_3080A] == [0] * 48 and per[T_3080B] == [0] * 48
    assert f"seat0: headroom=0 reason=arena born full (Marlin: one exportable VMM allocation per layer) (bought 400, fullest layer 154, would be {400 - min(C_3080)})" in note
    assert spare[3] == 54, "the V100 is not touched by the 3080 rule"


# ------------------------------------------------------------------------------------------------------------------------ (4) host wiring
def _wired(monkeypatch, caplog, slots=(4, 2, 2, 2, 8), v100b=2):
    import test_formhp_v100_room_1106 as R

    cards = (topo.PeerCard(name="3080a", link_gbs=20.0), topo.PeerCard(name="3080b", link_gbs=20.0),
             topo.PeerCard(name="v100a", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=11.1, vram_mib=16144),
             topo.PeerCard(name="v100b", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=3.3, vram_mib=16144, prefill=True, prefill_rows="compact"))
    d = R._driver()
    caps_before = {k: v for k, v in d._caps.items() if k[1] in (T_3080A, T_3080B)}
    ex = types.SimpleNamespace(tables=d.executor.tables, cfg=types.SimpleNamespace(tier_class=(0, 1, 1, 2, 1, 1)))
    rt = types.SimpleNamespace()
    boot = _boot({T_3080A: [2, 2], T_3080B: [2, 2], T_V100A: [2, 2], T_V100B: [v100b, v100b]}, slots=slots)   # 2 layers like the driver's map
    with caplog.at_level(logging.INFO, logger=fc.logger.name):
        fc._wire_v100_room(d, ex, rt, boot, cards, fc.external_swap_seats(cards))
    return d, ex, rt, caps_before


def test_the_host_wires_the_peer_headroom_without_an_external_process(monkeypatch, caplog):
    d, ex, rt, caps_before = _wired(monkeypatch, caplog)
    msgs = [r.getMessage() for r in caplog.records]
    on = [m for m in msgs if m.startswith("FORMHP-V100-ROOM ON")]
    assert len(on) == 1, msgs
    # nemochonk-1223: a card the plan filled to its last row is in the chain too, the faster link first (Qwen 23.12.: left out, it took no part in the exchange for the whole boot)
    assert d.v100_room is True and d.room_tiers == (T_V100A, T_V100B)
    assert rt.v100_spare_by_seat == {2: 0, 3: 6}
    assert d._spares(0, T_V100B) == list(range(2, 8)) and d._spares(1, T_V100B) == list(range(2, 8)), "6 free homes per layer above the 2 placed"
    assert d._spares(0, T_V100A) == [], "a full card keeps no free home"
    assert {k: v for k, v in d._caps.items() if k[1] in (T_3080A, T_3080B)} == caps_before, "rank 1 / 2: the cascade's rows are untouched"
    assert any("peer headroom" in m and "seat2: headroom=0 reason=card full" in m for m in msgs), "the full card is named with its numbers"


def test_all_cards_full_stays_off_and_says_so(monkeypatch, caplog):
    d, ex, rt, caps_before = _wired(monkeypatch, caplog, slots=(4, 2, 2, 2, 2))
    assert not getattr(d, "v100_room", False)
    assert any("FORMHP-V100-ROOM OFF (peer headroom 0 on every partner card)" in r.getMessage() for r in caplog.records)


def test_room_switch_keeps_it_off(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_ROOM", "0")
    d, ex, rt, caps_before = _wired(monkeypatch, caplog)
    assert not getattr(d, "v100_room", False) and not hasattr(rt, "v100_spare_by_seat")
    assert any("FORMHP-V100-ROOM OFF" in r.getMessage() for r in caplog.records)


# ------------------------------------------------------------------------------------------------------------------------ (5) the rank
def _runner(rank, n_layers):
    import torch

    class _Mod(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self._formhp_tier_module = True
            self.num_local_experts = n
            self.quant_method = type("OneCatTierMoEMethod", (), {})()

    model = torch.nn.Module()
    for i in range(n_layers):
        model.add_module(f"l{i}", _Mod(C_V100B[i]))
    return types.SimpleNamespace(model=model, tp_rank=rank, gpu_id=0, is_draft_worker=False)


class _FakeLib:
    def __init__(self, assignment):
        import torch

        self.experts = {int(L): list(v) for L, v in assignment.items()}
        self.plan = {"total": 8760 << 20}
        self.dev = torch.device("cpu")


def _finish(monkeypatch, caplog, rank, role, margin=1695):
    import flliper.srt.runtime_context as rc

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setattr(fc, "exchange_kw_for", lambda sa: {"max_decode_rows": 48, "decode_buckets": (1, 2, 4, 8, 16, 32, 48), "sub_chunk_rows": 2048})
    monkeypatch.setattr(rc, "get_server_args", lambda: types.SimpleNamespace())
    monkeypatch.setattr(fc.fw, "formhp_active", lambda: True)
    fc.set_process_boot(_boot(), role)
    fc.set_process_profile(cp.SM70)
    calls = []

    def make(model_dir, assignment, device, **kw):
        calls.append(kw)
        kw["log"](f"[v100x] VRAM plan cuda:0 (Tesla V100): ... -> 8241 MiB to place out of 15467 MiB free (card 16144 MiB): margin {margin} MiB")
        return _FakeLib(assignment)

    with caplog.at_level(logging.INFO):
        lib = fc.finish_tier_modules(_runner(rank, 48), make=make)
    assert lib is not None and len(calls) == 1
    return calls[0], [r.getMessage() for r in caplog.records]


def test_the_rank_builds_its_arena_with_the_plan_headroom(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_ROWS_BY_NEED", "0")   # formhp-central-1118 ll: this pins the arena born with exactly the booked homes (the old rule)
    kw, msgs = _finish(monkeypatch, caplog, rank=4, role="peer4")
    assert kw["spare"] == {l: 88 - n for l, n in enumerate(C_V100B)}, "V100b: each layer's bought 88 less its own experts (layer-wise); mutant spare=0 (the 14.-16.11. state) fails here"
    assert any(m.startswith("FORMHP-V100-ROOM peer headroom rank=4 seat=3") and "headroom=54/layer" in m and f"{88 * 48 - sum(C_V100B)} free homes" in m for m in msgs), msgs
    assert any("predicted_margin_mib=1695 planlinie=1024 (planning line met)" in m for m in msgs)
    line = next(m for m in msgs if m.startswith("FORMHP-TIER-MODULE"))
    assert "spare=54" in line and "spare=0" not in line


def test_a_card_with_fewer_experts_on_some_layers_has_headroom_there_zero_on_the_full_ones(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_ROWS_BY_NEED", "0")   # formhp-central-1118 ll: this pins the arena born with exactly the booked homes (the old rule)
    """formhp-z2r4-1116: v100a was 'card full' on ALL 48 layers (bought 85 against ONE layer with 96); now layer 0 (77 experts) has 8 free homes, layer 3 (96) none"""
    kw, msgs = _finish(monkeypatch, caplog, rank=3, role="peer3", margin=896)
    sp = kw["spare"]
    assert isinstance(sp, dict) and sp[0] == 8 and sp[3] == 0 and sp == {l: max(0, 85 - n) for l, n in enumerate(C_V100A)}
    assert any("rank=3 seat=2" in m and "headroom=" in m and "layer-wise" in m for m in msgs) or any("rank=3 seat=2" in m for m in msgs), msgs
    assert any("predicted_margin_mib=896 planlinie=1024 (below the planning line: a named plan deviation, nothing refused)" in m for m in msgs)


def test_swaps_off_and_room_switch_build_without_headroom(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_MEMBER_SWAPS", "0")
    kw, msgs = _finish(monkeypatch, caplog, rank=4, role="peer4")
    assert kw["spare"] == 0 and any("FORMHP-V100-ROOM OFF peer headroom rank=4" in m for m in msgs)


def test_room_switch_off_builds_without_headroom(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_ROOM", "0")
    kw, msgs = _finish(monkeypatch, caplog, rank=4, role="peer4")
    assert kw["spare"] == 0 and any("FORMHP-V100-ROOM OFF peer headroom rank=4" in m for m in msgs)


def test_a_marlin_card_never_reaches_the_library(monkeypatch, caplog):
    fc.set_process_boot(_boot(), "peer1")
    fc.set_process_profile(cp.SM86)
    assert cp.SM86.build_tier_experts("/c", {}, None, spare=46) is None, "the 3080 path builds no 1cat library: spare is not even looked at"


# ======================================================================================================================== Z2B2 (boot d27339c3d0: the crash)
class _IngestLib:
    """What OneCatTierExperts reads of the library: experts (positional), cap (layer_capacity), dev."""

    def __init__(self, n, spare, layers=2):
        import torch

        self.dev = torch.device("cpu")
        self.experts = {L: list(range(n)) for L in range(layers)}
        self.cap = {L: min(512, n + spare) for L in range(layers)}


def test_boot_d27339c3d0_crash_a_landing_in_a_headroom_row_does_not_throw():
    """RED FIRST (TP4: 'layer 0: the arena owns an expert in row >= 34, the id table the graphs read has 34 rows'): the id table is built over the CAPACITY, and
    ``refresh_ids`` after a COMMIT that lands an expert in row >= n fills it in place."""
    import torch
    from flliper.srt.layers.moe import formhp_onecat_tier as ot

    lib = _IngestLib(34, 47)
    ex = ot.OneCatTierExperts(lib)
    tbl = ex._id_table[0]
    ptr, shape = tbl.data_ptr(), tuple(tbl.shape)
    assert shape == (81,), "the table the graphs read has the arena's capacity (34 + 47), not the occupied 34"
    assert int(tbl[33]) == 33 and int(tbl[34]) == -1 and int(tbl[80]) == -1
    owner = {0: np.full(81, -1, np.int32), 1: np.full(81, -1, np.int32)}
    owner[0][:34] = np.arange(34)
    owner[0][40] = 200                                  # the first landing in a headroom row (the crash)
    ex.refresh_ids([0], owner)
    assert int(ex._id_table[0][40]) == 200 and tuple(ex._id_table[0].shape) == shape and ex._id_table[0].data_ptr() == ptr, "in place: the address the captured graphs baked never moves"
    slots = torch.tensor([[40, 3, -1]])
    assert ex.ids_of(0, slots).tolist() == [[200, 3, -1]]
    owner[0][40] = -1                                   # the expert leaves again
    ex.refresh_ids([0], owner)
    assert int(ex._id_table[0][40]) == -1 and ex._id_table[0].data_ptr() == ptr


def test_a_table_over_the_occupied_length_would_throw_the_old_crash():
    """The mutant (table over n): the same landing raises the boot's error -- the guard the table over the capacity exists for."""
    import torch
    from flliper.srt.layers.moe import formhp_onecat_tier as ot

    lib = _IngestLib(34, 0)                              # a library without headroom: cap == n
    ex = ot.OneCatTierExperts(lib)
    owner = {0: np.full(81, -1, np.int32)}
    owner[0][40] = 200
    with pytest.raises(ot.OneCatTierError, match="row >= 34"):
        ex.refresh_ids([0], owner)


def test_host_homes_and_library_capacity_agree_on_every_layer_with_the_real_counts():
    """Host ``_caps`` = n_l + per[l]; library cap = layer_capacity(n_l, spare of layer l) = n_l + spare_l; the adapter's table = that cap -- on all 48 layers of different n_l."""
    from flliper.srt.layers.moe import formhp_v100_experts as X
    from flliper.srt.layers.moe import formhp_onecat_tier as ot

    spare, per, _ = fc.peer_headroom_for(_boot(), _cards(), [3])
    homes = per[T_V100B]
    sp_map = {l: homes[l] for l in range(48)}                      # what finish_tier_modules hands the library
    caps = {l: X.layer_capacity(n, X._sp(sp_map, l)) for l, n in enumerate(C_V100B)}
    assert all(caps[l] == n + homes[l] for l, n in enumerate(C_V100B)), "the host's cap per layer (placed + homes) equals the library's"
    lib = types.SimpleNamespace(dev=__import__("torch").device("cpu"), experts={l: list(range(n)) for l, n in enumerate(C_V100B)}, cap=caps)
    ex = ot.OneCatTierExperts(lib)
    assert all(int(ex._id_table[l].shape[0]) == caps[l] for l in caps)
    assert max(caps.values()) <= PLAN_SLOTS[4], "no layer above the bought slots"
    # the library's own plan counts the layer-wise arena
    assignment = {l: list(range(n)) for l, n in enumerate(C_V100B)}
    p_map = X.vram_plan(assignment, spare=sp_map)
    p_uni = X.vram_plan(assignment, spare=min(homes))
    assert p_map["slots"] == 4 * sum(caps.values()) or p_map["arena"] > p_uni["arena"], (p_map["slots"], p_uni["slots"])


def test_separate_env_on_host_and_rank_shows_in_the_comparison_line(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_V100_SPARE_SLOTS", raising=False)
    sp, per, _ = fc.peer_headroom_for(_boot(), _cards(), [3])
    host = vr.headroom_fingerprint(3, sp[3], per[T_V100B], "host")
    rank = vr.headroom_fingerprint(3, sp[3], per[T_V100B], "rank")
    assert host.split("crc=")[1] == rank.split("crc=")[1], "same plan, same env: the same crc"
    monkeypatch.setenv("FLLIPER_FORMHP_V100_SPARE_SLOTS", "10")              # the rank's env differs
    sp2, per2, _ = fc.peer_headroom_for(_boot(), _cards(), [3])
    rank2 = vr.headroom_fingerprint(3, sp2[3], per2[T_V100B], "rank")
    assert sp2[3] == 10 and host.split("crc=")[1] != rank2.split("crc=")[1], "a divergence is read from the two lines at boot, not first as a NACK"


def test_the_rank_prints_the_same_comparison_line_the_host_does(monkeypatch, caplog):
    kw, msgs = _finish(monkeypatch, caplog, rank=4, role="peer4")
    sp, per, _ = fc.peer_headroom_for(_boot(), _cards(), [3])
    want = vr.headroom_fingerprint(3, sp[3], per[T_V100B], "rank")
    assert want in msgs


def test_the_host_prints_its_comparison_line(monkeypatch, caplog):
    d, ex, rt, caps_before = _wired(monkeypatch, caplog)
    assert any("peer headroom CHECK host seat=3 headroom=6/layer homes=12 layers=2 crc=" in r.getMessage() for r in caplog.records)


def test_a_failed_headroom_on_the_rank_stops_the_boot_never_spare_zero(monkeypatch, caplog):
    import flliper.srt.runtime_context as rc

    def boom(*a, **k):
        raise ValueError("no plan")

    monkeypatch.setattr(fc, "peer_headroom_for", boom)
    monkeypatch.setattr(fc, "exchange_kw_for", lambda sa: {"max_decode_rows": 48, "decode_buckets": (1, 2, 4, 8), "sub_chunk_rows": 2048})
    monkeypatch.setattr(rc, "get_server_args", lambda: types.SimpleNamespace())
    monkeypatch.setattr(fc.fw, "formhp_active", lambda: True)
    fc.set_process_boot(_boot(), "peer4")
    fc.set_process_profile(cp.SM70)
    with pytest.raises(fc.FormhpConstructError, match="refusing a silent spare 0"):
        fc.finish_tier_modules(_runner(4, 48), make=lambda *a, **k: pytest.fail("no library may be built with a spare the host does not share"))


def test_lend_topology_names_the_headroom_seats_and_the_off_reason(monkeypatch):
    drv = types.SimpleNamespace(v100_room=True, room_tiers=(T_V100B,), seat_of_tier={T_V100A: 2, T_V100B: 3})
    assert fc._lend_room_seats(drv, ()) == (3,)
    assert fc._lend_room_seats(drv, (2, 3)) == (2, 3), "external processes keep their own seats"
    assert fc._lend_room_seats(types.SimpleNamespace(v100_room=False), ()) == ()
    assert "no partner card has peer headroom" in fc._room_off_reason(vr)
    monkeypatch.setenv("FLLIPER_FORMHP_V100_ROOM", "0")
    assert fc._room_off_reason(vr) == "FLLIPER_FORMHP_V100_ROOM=0"
    monkeypatch.delenv("FLLIPER_FORMHP_V100_ROOM")
    monkeypatch.setenv("FLLIPER_FORMHP_EXTERNAL_PEERS", "2")
    assert "reserve failed" in fc._room_off_reason(vr)


def test_the_memory_bill_does_not_count_uncommitted_headroom_as_taken(monkeypatch, caplog):
    import torch

    M = 1 << 20
    plan = {"stage": 1024 * M, "graph_prefill": 238 * M, "total": 14500 * M, "resident": 519 * M, "arena": 10700 * M, "graph_decode": 1024 * M, "free_at_init": 15467 * M, "torch_at_init": 158 * M}

    def line(headroom, committed_mib):
        fc._ONECAT.clear()
        fc._ONECAT["headroom"] = headroom
        lib = types.SimpleNamespace(plan=plan, vmm=types.SimpleNamespace(committed_bytes=lambda: committed_mib * M))
        fc._ONECAT["lib"] = lib
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (7000 * M, 16144 * M))
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        peer = types.SimpleNamespace(graph=types.SimpleNamespace(pf=types.SimpleNamespace(pfg=types.SimpleNamespace(pool_mib=1.0))), exchange=types.SimpleNamespace(rank=4))
        return fc.v100_member_bill_line(peer, "peer4")

    without = line(0, 4980)
    with_h = line(47, 4980)
    assert "uncommitted headroom 0)" in without
    assert "uncommitted headroom 5720)" in with_h, with_h          # 10700 planned arena - 4980 backed
    f0 = int(without.split("forecast ")[1].split(" MiB")[0]); f1 = int(with_h.split("forecast ")[1].split(" MiB")[0])
    assert f1 - f0 == 5720, "the forecast gives back the rows nobody claimed: a deficit check is not made blind by the planned-but-unbacked arena"



def test_ll_the_rank_builds_its_arena_with_va_rows_up_to_128_per_layer(monkeypatch, caplog):
    """formhp-central-1118 ll: with FLLIPER_FORMHP_V100_ROWS_BY_NEED on (default) the arena has VA rows up to 128 per layer (a free row costs no VRAM until an expert lands);
    the booked homes (the headroom line, the host's add_spare_slots) stay the plan's."""
    kw, msgs = _finish(monkeypatch, caplog, rank=4, role="peer4")
    assert kw["spare"] == {l: 128 - n for l, n in enumerate(C_V100B)}
    assert any(m.startswith("FORMHP-V100-ROOM peer headroom rank=4 seat=3") and "headroom=54/layer" in m for m in msgs), msgs
    assert any(m.startswith("FORMHP-V100-ROWS-BY-NEED rank=4") for m in msgs), msgs
