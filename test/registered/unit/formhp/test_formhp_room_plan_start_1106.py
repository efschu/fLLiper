# SPDX-License-Identifier: Apache-2.0
"""formhp-room-plan-start-1106 (F6): without a lend history the external partners' room reserve starts at the plan's priced chunk-room
lend, never above what is free. CPU only.

Boot 1106_214156: ``FORMHP-V100-ROOM ON ... source: lend no lend history on this key -> 0 expert-layers ...; target 0/layer`` -> 2 places per
layer per seat (the ring minimum), while every chunk asked 900-970 MiB of room and the rest went to a CPU tier without rows.

Pinned:
  * no history, no assumed lend: the reserve = the plan start (MiB / expert-layer bytes, spread over the layers, the faster link first),
    capped by each card's VRAM fit and 128 per layer -- never more than free; the source is named (ON line + RESERVE);
  * a measured history wins over the plan start; the switch off = the ring minimum as before; mutant (no plan start handed in) -> 2/2;
  * ``room_plan_start_mib``: CHUNK-FIT's plan price of the boot's chunk less the decode cache the plan booked;
  * three cards: the reserve is never computed (no external swapping seat);
  * FEATURE-EFFECT v100-room names reserve_src / reserve_per_layer / reserve_start_mib;
  * CPU-WARM: an empty CPU tier (no registered expert) hands the arenas' row bytes to the warm-up instead of 0 (max_sel 1); a CPU rest
    keeps the call unchanged.
"""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

T4, T5 = 4, 5
MIB = 1 << 20


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    vr.reset_for_tests()
    monkeypatch.delenv(vr.SPARE_ENV, raising=False)
    monkeypatch.delenv(vr.PLAN_START_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_V100_ROOM_LEND_MIB", raising=False)
    # formhp-growlane-1107: this file sizes the ROOM's share; the stage surplus above it (default on) is test_formhp_growlane_1107's
    monkeypatch.setenv(vr.SURPLUS_ENV, "0")
    yield
    vr.reset_for_tests()


def _cards():
    return (topo.PeerCard(name="a", link_gbs=20.0), topo.PeerCard(name="b", link_gbs=20.0),
            topo.PeerCard(name="x16", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=11.1, vram_mib=16160),
            topo.PeerCard(name="x4", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=3.3, vram_mib=16160))


def _tier_of(L=2, E=16):
    t = np.zeros((L, E), np.uint8)
    t[:, 8:10] = 1
    t[:, 10:12] = 2
    t[:, 12:14] = T4
    t[:, 14:16] = T5
    return t


def _reserve(monkeypatch, plan_start, history=(0.0, 0, "no lend history on this key"), caps=(10, 50)):
    monkeypatch.setattr(tc, "plan_lend_peak_mib", lambda m, c, e=None: history)
    monkeypatch.setattr(vr, "vram_fit", lambda asg, mib, _c=iter(caps): (lambda r, cap=next(_c): r <= cap))
    return vr.boot_reserve(_tier_of(), _cards(), [2, 3], model_dir="/m", budgets_mib=(32000, 20000, 20000, 16160, 16160),
                           layer_bytes=MIB, plan_start=plan_start)


def test_no_history_starts_at_the_plan_lend_x16_first(monkeypatch):
    spare, per, note = _reserve(monkeypatch, (64.0, "plan: test 64 MiB"))
    # 64 MiB / 1 MiB = 64 expert-layers over 2 layers = 32 per layer: the faster link takes 10 (its VRAM), the other 22
    assert spare == {2: 10, 3: 22} and per[T4] == [10, 10] and per[T5] == [22, 22]
    assert vr.RESERVE == {"src": "plan", "per_layer": 32, "start_mib": 64.0, "free_min": 32, "room_per_layer": 32, "surplus_per_layer": 0, "room_by_tier": {4: 10, 5: 22}, "margin_mib": vr.RESERVE["margin_mib"]}
    assert "plan: test 64 MiB" in note and vr.PLAN_START_ENV in note
    on = vr.on_line(spare, {2: T4, 3: T5}, per, note, (1, 2, T4, T5))
    assert "reserve_src=plan start_mib=64" in on


def test_never_more_than_free(monkeypatch):
    spare, _per, _note = _reserve(monkeypatch, (1e6, "plan: huge"))
    assert spare == {2: 10, 3: 50}  # each card's VRAM fit caps it (128 per layer is the other cap)
    vr.reset_for_tests()
    spare2, _p, _n = _reserve(monkeypatch, (1e6, "plan: huge"), caps=(1000, 1000))
    assert spare2 == {2: 128 - 2, 3: 128 - 2}  # 128 experts per layer minus the card's own 2


def test_history_wins_and_switch_off_and_mutant(monkeypatch):
    spare, _p, note = _reserve(monkeypatch, (900.0, "plan"), history=(8.0, 3, "peak 8 MiB of n=3"))
    assert spare == {2: 4, 3: 2} and vr.RESERVE["src"] == "history" and "peak 8 MiB" in note
    monkeypatch.setenv(vr.PLAN_START_ENV, "0")
    spare, _p, _n = _reserve(monkeypatch, (900.0, "plan"))
    assert spare == {2: 2, 3: 2} and vr.RESERVE["src"] == "none"  # the ring minimum, as before
    monkeypatch.delenv(vr.PLAN_START_ENV)
    spare, _p, _n = _reserve(monkeypatch, None)  # mutant: no plan start handed in (the boot of 1106_214156)
    assert spare == {2: 2, 3: 2}


def test_room_plan_start_is_the_chunk_fit_price_less_the_booked_decode_cache(monkeypatch):
    from flliper.srt import formhp_chunk_fit as cf

    seen = []
    monkeypatch.setattr(cf, "plan_need_bytes", lambda rows: seen.append(rows) or 3000 * MIB)
    boot = types.SimpleNamespace(inputs=types.SimpleNamespace(prefill_chunk_tokens=4096),
                                 plan=types.SimpleNamespace(posts=types.SimpleNamespace(allocator_cache_gib=1.0)))
    mib, note = fc.room_plan_start_mib(boot)
    assert seen == [4096] and mib == pytest.approx(3000 - 1024) and "4096-row chunk" in note
    # the construct hands it to boot_reserve
    import inspect

    assert "plan_start=room_plan_start_mib(boot)" in inspect.getsource(fc._v100_boot_reserve)
    # unpriceable: 0 and the reason (the ring minimum then)
    assert fc.room_plan_start_mib(types.SimpleNamespace())[0] == 0.0


def test_three_cards_never_compute_the_reserve(monkeypatch):
    monkeypatch.setattr(vr, "boot_reserve", lambda *a, **k: (_ for _ in ()).throw(AssertionError("reserve computed on 3 cards")))
    cards = (topo.PeerCard(name="a", link_gbs=20.0), topo.PeerCard(name="b", link_gbs=20.0))
    assert fc.external_swap_seats(cards) == [] or not fc.external_swap_seats(cards)
    assert fc.v100_room_reserve(types.SimpleNamespace(), None, cards) is None


def test_effect_line_names_the_reserve(monkeypatch):
    _reserve(monkeypatch, (64.0, "plan"))
    vr.note_out(5)
    vr.note_cpu_victims(1)
    line = vr.hold_end_line(0, 3)
    assert "reserve_src=plan reserve_spare_per_layer=32 reserve_free_min_per_layer=32 reserve_start_mib=64" in line and "v100=5 cpu=1" in line


# ------------------------------------------------------------------------------------------------------------------------------
# CPU-WARM: the empty CPU tier's row bytes reach the warm-up
# ------------------------------------------------------------------------------------------------------------------------------
class _WarmTier:
    def __init__(self):
        self.tier = types.SimpleNamespace(place=lambda experts, pin=False: list(experts))
        self.registered = {}
        self.warm_kw = None

    def register_layer(self, layer, experts):
        self.registered[layer] = dict(experts)

    def warm_install(self, routers, row_of, **kw):
        self.warm_kw = kw


class _Rt:
    def __init__(self, cfg, n_layers, n_experts):
        self.cfg, self.tiers, self.doors = cfg, [_WarmTier()], [object()]

    def start(self):
        pass

    def close(self):
        pass


class _Eng:
    def __init__(self, cpu_arenas, pool=None):
        self.arenas = {l: pool.place(v) for l, v in cpu_arenas.items()}


def _row(filled):
    r = types.SimpleNamespace(gu=torch.zeros(4, 36, dtype=torch.uint8), down=torch.zeros(2, 36, dtype=torch.uint8))
    if not filled:
        r._reserve, r._filled = True, False
    return r


def _door(arenas):
    from flliper.srt import formhp_graph_wiring as wiring

    made = []

    def factory(cfg, n_layers, n_experts):
        made.append(_Rt(cfg, n_layers, n_experts))
        return made[-1]

    wiring.build_graph_door(arenas, hidden=64, topk=2, layers=2, door_rows=4, runtime_factory=factory, engine_factory=_Eng,
                            warm={"routers": [], "row_of": None}, min_rows=16)
    return made[0].tiers[0]


def test_cpu_warm_gets_the_row_bytes_of_an_empty_tier_and_the_cpu_rest_call_is_unchanged():
    t = _door({0: [_row(False), _row(False)], 1: [_row(False)]})  # reserve rows only: nothing registered
    assert t.registered == {0: {}, 1: {}} and t.warm_kw.get("expert_bytes_hint") == 4 * 36 + 2 * 36
    t2 = _door({0: [_row(True)], 1: [_row(True)]})  # a CPU rest: registered experts, the call as before
    assert "expert_bytes_hint" not in t2.warm_kw


def test_door_runtime_takes_the_hint_only_without_a_registered_expert():
    import inspect

    from flliper.srt.layers.moe import formhp_door_runtime as R

    src = inspect.getsource(R)
    assert "if expert_bytes <= 0 and int(expert_bytes_hint) > 0:" in src
