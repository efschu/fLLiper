# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ARENA-ENDS: what an expert arena in torch keeps mapped beyond its rows is a named post of the main card, reckoned by the granule and the lengths of its fields.

Qwen3.8-Flash-Next on an RTX 5090: "arena 14942.0 MiB mapped, 192 of 192 fields elastic" for 5 455 experts of 2 764 800 B, 14 383 MiB. The 559 between them were in a post nobody had named (353 MiB) and, for the rest, in none: the
self-test behind the load said 173 MiB unbooked. The real lattice of the arena, the real plan and book. CPU only, plain pytest."""
from __future__ import annotations

import logging
import os
import random
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_vramledger_1029 as T  # noqa: E402
from flliper.srt import formhp_expert_format as ef  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_model_geometry as fmg  # noqa: E402
from flliper.srt import formhp_va_head as fva  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt.expfmt.descriptor import FormatDescriptor  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MIB, G = 1 << 20, V.GRANULE_DEFAULT
NVFP4 = FormatDescriptor("fp4-e2m1", 4, 16, "float8_e4m3fn", "modelopt", second_scale="global", second_scale_dtype="float32")
QWEN = types.SimpleNamespace(hidden=2560, moe_intermediate=640, num_experts=512, num_layers=48)
#: bytes of an expert in each field: codes of the first two matrices and of the third, and their scales
FIELDS = (1638400, 819200, 204800, 102400)
SEEN = 14942.0 - 5455 * 2764800 / MIB


@pytest.fixture(autouse=True)
def _alone(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", str(tmp_path / "ledger.json"))
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_ARM", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_VA_HEADROOM", raising=False)
    monkeypatch.setattr(ke, "armed", lambda env=None: True)
    vl.set_plan(None)
    monkeypatch.setitem(vl._CARD, "ledger", None)
    yield
    vl.set_plan(None)


def _beyond(rows, virtual):
    """Bytes the arena's own lattice maps beyond ``rows`` rows of a layer, ``virtual`` more without pages behind them."""
    out = 0
    for b in FIELDS:
        alloc = V.align_up((rows + virtual) * b, G)
        out += ke._alloc_keep_bytes(alloc, [(V.RowTensorGeom("f", rows, rows + virtual, b, alloc), 0, 0, rows)], G) - rows * b
    return out


def test_the_post_is_what_the_lattice_maps_beyond_the_rows():
    """MUTANTS: the last granule of a field is forgotten (190 MiB); the slack behind the tensor alone is counted."""
    assert sum(FIELDS) == 2764800
    r = ke.arena_ends_for(NVFP4, QWEN)
    assert r["bytes"] == pytest.approx(48 * sum(_beyond(n, 130) for n in range(1, 513)) / 512, abs=2) and r["fields"] * r["layers"] == 192
    assert r["bytes"] / MIB == pytest.approx(568.4, abs=0.1) and abs(r["bytes"] / MIB - SEEN) < 10


def test_the_rows_of_a_plan_say_it_to_the_byte():
    rng = random.Random(1)
    rows = [(rng.randint(93, 132), rng.choice((0, 130))) for _ in range(48)]
    assert ke.arena_ends_of(NVFP4, QWEN, rows) == sum(_beyond(n, more) for n, more in rows)
    assert ke.arena_ends_of(None, QWEN, rows) is None


def test_a_plan_whose_own_rows_leave_more_is_made_again_with_that(monkeypatch):
    """Nine starts had 567 to 674 MiB where the mean is 569. MUTANT (the first plan stands): up to 105 MiB of experts too many, and the start finds out when they are on the card."""
    from flliper.srt import formhp_construct as fc

    left, made = {5455: 674, 5415: 640, 5427: 690}, []

    def solve(_inputs):
        ends = fc._SOLVE_CTX["arena_ends"] or 569
        rows = {569: 5455, 674: 5415, 690: 5400}[ends]
        made.append(ends)
        return types.SimpleNamespace(rows=rows, num_layers=2, rows_of=lambda role, l: rows, vram_ledger=types.SimpleNamespace(cards=[types.SimpleNamespace(side_mib={vl.ARENA_ENDS_ITEM: ends})]))

    monkeypatch.setattr(fc, "_solve_boot_plan", solve)
    monkeypatch.setattr(fva, "_plan_rows", lambda bp, layer: 130)
    monkeypatch.setattr(ke, "arena_ends_of", lambda d, g, layers: left[layers[0][0]] * MIB)
    monkeypatch.setitem(fc._SOLVE_CTX, "arena_ends", None)
    bp = fc._arena_ends_settled(None, solve(None))
    assert made == [569, 674] and bp.rows == 5415, "640 are left by those rows, 674 are booked: that stands"
    made.clear()
    fc._SOLVE_CTX["arena_ends"] = None
    left[5415] = 690
    left[5400] = 700                                                             # (never settled: the last one stands, the guard ends it)
    monkeypatch.setattr(fc, "_solve_boot_plan", lambda i: solve(i) if (fc._SOLVE_CTX["arena_ends"] or 0) <= 690 else types.SimpleNamespace(vram_ledger=None))
    assert fc._arena_ends_settled(None, solve(None)).vram_ledger is None and made == [569, 674, 690]
    none = types.SimpleNamespace(vram_ledger=None)
    assert fc._arena_ends_settled(None, none) is none, "no ledger, nothing to settle"


def test_the_second_plan_books_what_the_first_ones_rows_leave(monkeypatch):
    monkeypatch.setattr(ef, "current", lambda: types.SimpleNamespace(descriptor=NVFP4))
    monkeypatch.setattr(fmg, "boot_geometry", lambda: QWEN)
    kw = dict(key="k", totals_mib=(32607,), user_reserve_mib=(0,), roles=("host",))
    assert vl.plan_ledger(**kw).cards[0].side_mib[vl.ARENA_ENDS_ITEM] == 569
    assert vl.plan_ledger(**kw, arena_ends_mib=674).cards[0].side_mib[vl.ARENA_ENDS_ITEM] == 674
    monkeypatch.setattr(ke, "armed", lambda env=None: False)
    assert vl.ARENA_ENDS_ITEM not in vl.plan_ledger(**kw, arena_ends_mib=674).cards[0].side_mib


def test_what_is_free_behind_a_field_is_not_in_the_pools_post_as_well(monkeypatch):
    """A field of 100 rows and more has a segment of its own; where 1 MiB or more is left of it, torch splits that off and calls it free. MUTANT (it is counted): 59 to 158 MiB are booked twice, in eight starts of nine."""
    import torch
    from flliper.srt.managers import pdflip_memory_saver as ms

    def seg(*blocks):
        return {"blocks": [{"address": a, "size": int(n * MIB), "state": s} for a, n, s in blocks]}

    on, off = "active_allocated", "inactive"
    segments = [seg((1 << 30, 380.75, on), (2 << 30, 1.25, off)), seg((3 << 30, 6.25, on), (4 << 30, 13.75, off)), seg((5 << 30, 20, off))]
    monkeypatch.setattr(ms, "_TAG_MEM_POOLS", {"weights": types.SimpleNamespace(snapshot=lambda include_traces=False: segments)})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(vl.BLOCK_ENDS, "arenas", {1 << 30})
    assert vl.tag_pools_inactive_mib() == pytest.approx(35.0), "nobody books the arena's ends: they stay where they were"
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking({}), key="k", boot="b", mem=T.FakeMem(), clock=T.Clock())
    led.book(vl.ARENA_ENDS_ITEM, 569.0, "load")
    monkeypatch.setitem(vl._CARD, "ledger", led)
    assert vl.tag_pools_inactive_mib() == pytest.approx(33.75)
    assert ms.tag_pool_occupancy("weights")["inactive_gib"] == pytest.approx(35 / 1024) and ms.tag_pool_occupancy("weights", {1 << 30})["active_gib"] == pytest.approx(387 / 1024)


def test_an_arena_without_rows_behind_it_has_only_the_pieces_begun(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VA_HEADROOM", "0")
    assert not fva.enabled()
    r = ke.arena_ends_for(NVFP4, QWEN)
    assert r["last"] == 0 and r["bytes"] == pytest.approx(48 * sum(V.align_up(n * b, G) - n * b for b in FIELDS for n in range(1, 513)) / 512, abs=2)


def test_who_has_no_such_arena_books_nothing(monkeypatch):
    assert ke.arena_ends_for(None, QWEN) is None
    assert ke.arena_ends_for(FormatDescriptor("int-sym", 4, 128, "bfloat16", "ct-pack-quantized"), QWEN) is None
    assert ke.arena_ends_for(NVFP4, types.SimpleNamespace(hidden=256, moe_intermediate=128, num_experts=8, num_layers=4)) is None, "its fields share segments"
    assert ke.arena_ends_for(NVFP4, None) is None
    monkeypatch.setattr(ke, "armed", lambda env=None: False)
    assert ke.arena_ends_for(NVFP4, QWEN) is None, "no ladder: the arena is the host's own, FORMHP-LEND-VMM books its rounding"


def _booking(side):
    return vl.CardBooking(card=0, role="host", total_mib=32607, user_reserve_mib=0, oom_step_mib=0, oom_note="", remainder_mib=0, remainder_note="", side_mib=side)


def test_it_is_a_post_of_the_main_card_and_not_held_back_from_the_pools_again(monkeypatch):
    """It is there from the load on, so what the pools find free has it already. So are the ends of torch's blocks. MUTANT (they count like the rooms a prompt needs later): the K/V pool is 569 MiB smaller."""
    monkeypatch.setattr(ef, "current", lambda: types.SimpleNamespace(descriptor=NVFP4))
    monkeypatch.setattr(fmg, "boot_geometry", lambda: QWEN)
    side = vl.host_side_items_mib(355)
    assert side[vl.ARENA_ENDS_ITEM] == 569
    others = {k: v for k, v in side.items() if k != vl.ARENA_ENDS_ITEM}
    a, b = _booking({**side, vl.BLOCK_ENDS_ITEM: 18}), _booking(others)
    assert a.pool_holdback_mib() == b.pool_holdback_mib() and a.runtime_line_mib() == b.runtime_line_mib()
    assert a.extra_terms_gib()[vl.ARENA_ENDS_ITEM] == pytest.approx(569 / 1024.0)


def test_the_plan_has_it_in_the_place_of_the_post_without_a_name(monkeypatch):
    """MUTANT (the nameless post stays beside it): most of it is booked twice, and as many experts are not on the card."""
    monkeypatch.setattr(ke, "armed", lambda env=None: False)                   # (the plan's K/V is not what is looked at)

    def host(mib):
        monkeypatch.setattr(vl, "arena_ends_book_mib", lambda: mib)
        bp = T._solve(vram_ledger=True)
        return bp, {e.name: e for e in vl.entries_for_card(bp, 0)}

    nameless = "runtime: unnamed lump (context, modules, non-model torch)"
    was, old = host(0)
    now, new = host(569)
    rest = old[nameless].mib
    assert rest > 0 and vl.ARENA_ENDS_ITEM not in old
    assert new[nameless].mib == pytest.approx(0.0, abs=1e-6) and new[vl.ARENA_ENDS_ITEM].mib == pytest.approx(569) and new[vl.ARENA_ENDS_ITEM].phase == "load"
    assert (now.plan.fixed_gib[0] - was.plan.fixed_gib[0]) * 1024 == pytest.approx(569 - rest, abs=0.01)
    assert now.plan.fixed_gib[1:] == pytest.approx(was.plan.fixed_gib[1:]), "no other card's"
    assert {k: e.mib for k, e in new.items() if k.startswith("runtime: ") and k != nameless} == pytest.approx({k: e.mib for k, e in old.items() if k.startswith("runtime: ") and k != nameless})


def test_the_start_books_what_it_mapped_and_says_a_figure_that_is_far_off(monkeypatch, caplog):
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking({}), key="k", boot="b", mem=T.FakeMem(), clock=T.Clock())
    assert vl.note_arena_ends(559 * MIB) is None, "no ledger"
    monkeypatch.setitem(vl._CARD, "ledger", led)
    assert vl.note_arena_ends(559 * MIB) is None and vl.ARENA_ENDS_ITEM not in led.entries, "no such post"
    led.book(vl.ARENA_ENDS_ITEM, 569.0, "load")
    with caplog.at_level(logging.INFO, logger=vl.logger.name):
        assert vl.note_arena_ends(int(SEEN * MIB)) == pytest.approx(SEEN, abs=0.01)
        assert led.entries[vl.ARENA_ENDS_ITEM].mib == pytest.approx(SEEN, abs=0.01) and led.entries[vl.ARENA_ENDS_ITEM].phase == "load"
        assert vl.note_arena_ends(900 * MIB) == 900.0
    said = [r for r in caplog.records if "FORMHP-ARENA-ENDS mapped" in r.getMessage()]
    assert [r.levelno for r in said] == [logging.INFO, logging.WARNING] and "a field stayed whole" in said[1].getMessage()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
