"""KEY-LOSS-WITNESS (formhp-cacheback3-1111, hf6q): the chain proof names who freed the slot whose key is gone.

hf6q: 'A2 CHAIN-KEY ... page 13: rows slot 4389, key slot -1 state 0' refused a 1341-page chain (the anchor at 242048 could not be loaded, five requests
re-prefilled ~221k tokens each); the only free line near slot 4389 was 'ARENA-FREE reason=claim_refused first=[4386,4387,4388,4389]' four minutes earlier,
and ARENA-FREE prints just the first 8 calls per reason. The arena keeps the LAST named free of every slot (bounded) and the proof's two messages carry it.
"""

import logging
import os
import shutil

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["FLLIPER_HICACHE_ARENA_QUEUE_REFS"] = "1"

import pytest
import torch

from flliper.srt.mem_cache.pool_host import arena_pool as ap
from flliper.srt.mem_cache.storage.file import hicache_arena as ha
from test_pdflip_chainkey_a2_1015 import TOTAL, _arena, _node, _pool, _rows, _verify  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")


def test_last_free_is_recorded_per_slot_and_named():
    ha._LAST_FREE.clear()
    assert ha.last_free_text(4389) == "none"
    ha._note_free("claim_refused", [4386, 4387, 4388, 4389])
    ha._note_free("chash_release", [4389])
    t = ha.last_free_text(4389)
    assert t.startswith("chash_release@"), t                       # the LAST free wins
    assert ha.last_free_text(4386).startswith("claim_refused@")
    assert ha.last_free_text(1) == "none"


def test_the_ledger_is_bounded():
    ha._LAST_FREE.clear()
    old = ha._LAST_FREE_MAX
    ha._LAST_FREE_MAX = 64
    try:
        ha._note_free("x", list(range(200)))
        assert len(ha._LAST_FREE) <= 64
    finally:
        ha._LAST_FREE_MAX = old
        ha._LAST_FREE.clear()


def test_the_chain_mismatch_message_names_the_last_free_of_the_rows_slot(tmp_path):
    ha._LAST_FREE.clear()
    arena = _arena(tmp_path, 2)
    pool = _pool(arena)
    (slot, st, gen), = arena.claim_slots(["Y"], [TOTAL])           # the rows' slot now holds ANOTHER key; "X" has no slot at all
    assert arena.complete_slots([slot], [gen], [(0, TOTAL)]) == [1]
    ha._note_free("claim_refused", [slot])
    node = _node(7, ["X"], _rows([slot]))
    with pytest.raises(ap.ArenaChainMismatch) as ei:
        _verify(pool, [node])
    msg = str(ei.value)
    assert "KEY-LOSS-WITNESS rows_slot=%d last_free=claim_refused@" % slot in msg, msg
    assert "claim=" in msg


def test_the_clean_chain_fast_path_line_carries_the_witness(tmp_path, caplog):
    ha._LAST_FREE.clear()
    arena = _arena(tmp_path, 2)
    pool = _pool(arena)
    (slot, st, gen), = arena.claim_slots(["Y"], [TOTAL])
    assert arena.complete_slots([slot], [gen], [(0, TOTAL)]) == [1]
    ha._note_free("claim_refused", [slot])
    node = _node(7, ["X"], _rows([slot]))
    caplog.set_level(logging.WARNING, logger=ap.logger.name)
    ap._CHAIN_KEY_N[:] = [0, 0]
    with pytest.raises(ap.ArenaChainMismatch):
        _verify(pool, [node])
    assert any("A2 CHAIN-KEY" in r.getMessage() and "KEY-LOSS-WITNESS last_free=claim_refused@" in r.getMessage() for r in caplog.records), caplog.text
