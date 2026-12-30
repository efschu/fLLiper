# SPDX-License-Identifier: Apache-2.0
"""formhp-7xb5-1109 (g): the room give-back sizes its map-up to the driver-room floor line, never all-or-nothing against a floor the map thread will refuse.

Live 7xb5 (b3f5678528): VRAMHAUS "zurueck 12217 MiB", ROOM-HANDBACK "partial: card free 12993 MiB pays 12208 of 12216 MiB; keeps 768" -> the map thread
(``d_seat_vram`` ``_room_verdict``) refused the 12224 MiB mapping ("would leave 769 MiB, under the floor 400 + the open prefill chunk need beyond the room 680 = 1080"), ~63 refusals
in a row ("fill stopped by a refused map-up ... owed again"), the return only booked and physically ~20 s later. The give-back's budget (free - keep + credit - chunk need) did not know
the ledger's open chunk need beyond the room. Now ``_giveback_budget`` is capped at ``free - line`` with the SAME line (``formhp_vram_ledger.card_floor_mib`` +
``open_need_beyond_room_mib``). MUTANT: the cap off (switch 0) leaves a budget the floor refuses. CPU only. One file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_vram_ledger as fvl  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as dsv  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_GIVEBACK_DRVLINE", raising=False)
    yield


def _ledger(monkeypatch, floor=400, beyond=680.0):
    monkeypatch.setattr(fvl, "card_floor_mib", lambda default: floor)
    monkeypatch.setattr(fvl, "open_need_beyond_room_mib", lambda: beyond)


def _budget(free=12993, keep=768, credit=0, chunk=0, owed=False):
    me = types.SimpleNamespace(drvroom_capped=0)
    b, deep = cf.ChunkFit._giveback_budget(me, free * MIB, keep * MIB, keep * MIB, 0, credit * MIB, chunk * MIB, owed)
    return b, deep, me


def test_the_budget_is_capped_at_the_floor_line_the_map_thread_enforces(monkeypatch):
    _ledger(monkeypatch)                                       # 7xb5: floor 400 + open need beyond the room 680 = 1080
    b, deep, me = _budget()
    assert b == (12993 - 1080) * MIB and deep is None, b // MIB
    assert me.drvroom_capped == 1
    # the SAME line as the map thread's verdict: a mapping of exactly the budget passes, one byte more is refused
    line = dsv.TmsSpans._room_line_bytes(None)[0]
    assert line == cf._drvroom_line_bytes() == 1080 * MIB
    assert 12993 * MIB - b >= line and 12993 * MIB - (b + 1) < line


def test_without_an_open_need_the_old_keep_stays_the_limit(monkeypatch):
    _ledger(monkeypatch, beyond=0.0)                           # line 400 < the give-back's own keep 768: nothing changes
    b, _d, me = _budget()
    assert b == (12993 - 768) * MIB and me.drvroom_capped == 0


def test_without_a_ledger_the_cap_is_off(monkeypatch):
    monkeypatch.setattr(fvl, "card_floor_mib", lambda default: (_ for _ in ()).throw(RuntimeError("no ledger")))
    assert cf._drvroom_line_bytes() == 0
    b, _d, _me = _budget()
    assert b == (12993 - 768) * MIB


def test_the_owed_step_budget_is_capped_too(monkeypatch):
    _ledger(monkeypatch)
    monkeypatch.setattr(cf, "_swap_job_active", lambda: False)
    me = types.SimpleNamespace(drvroom_capped=0, owed_keep_bytes=lambda plan, held: 400 * MIB, _owed_step_waits_for_fill=lambda: False, owed_step_swap_held=0, owed_step_fill_held=0)
    b, deep = cf.ChunkFit._giveback_budget(me, 12993 * MIB, 768 * MIB, 768 * MIB, 0, 0, 0, True)
    assert deep == 400 * MIB and b <= (12993 - 1080) * MIB, b // MIB


def test_mutant_the_cap_off_leaves_a_budget_the_floor_refuses(monkeypatch):
    _ledger(monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_GIVEBACK_DRVLINE", "0")
    b, _d, _me = _budget()
    line = dsv.TmsSpans._room_line_bytes(None)[0]
    assert b == (12993 - 768) * MIB and 12993 * MIB - b < line, "the old budget: the map thread refuses it (the 63 refusals of 7xb5)"
    with pytest.raises(AssertionError):
        assert 12993 * MIB - b >= line, "the real rule: the budget leaves the floor line free"
