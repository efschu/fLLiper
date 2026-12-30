# SPDX-License-Identifier: Apache-2.0
"""formhp-h2-1111: the load-back budget starts AT the idle cap when nothing runs, and the room gate folds the EXPECTED next-pass budget in.

Boot 034501: ``host load-back of 426176 rows not paid by the adder yet (free 39168 + eviction budget 0 rows; gate=loadback_no_room)`` -- the head needed seven
doublings (~35 s) to reach the idle cap while NOTHING ran (running=0, decode idle), and the gate only counted the MEASURED rise, which stays 0 while the memo/guard skips
the adder (circular: no walk -> no rise -> gate stays shut; only escape every 3 s). H2 (switch ``FLLIPER_FORMHP_LB_IDLE_START`` default AN): idle -> the per-pass budget IS
``CAP_IDLE_MS`` (1500 ms) from the first refusal pass; running -> the ladder with the busy cap (250 ms) exactly as before. The gate lift reads ``free + max(measured rise,
rows_budget_expected) >= need`` -- expected = budget over the measured ms/1k wall (floor 30 ms/1k when nothing measured -> 50k rows at the idle cap). Measure line
``PDFLIP-LOADBACK-EVICT requested=N evicted=M backup_wall=K ms/1k rid=...``, throttled: one per 2 s or head change (none was in the boot). CPU only, plain pytest, never -n.
MUTANTS: idle start off again (ladder everywhere) -> t1 red; gate without the expected figure -> t5 red; measure line removed -> t6 red. Checked red, restored.
"""

from __future__ import annotations

import logging
import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_room_gate as RG  # noqa: E402
from flliper.srt.mem_cache import lb_evict_budget as lbb  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for k in (lbb.ENV, lbb.IDLE_START_ENV, lbb.SCALE_ENV, lbb.SCALE_AFTER_ENV,
              lbb.CAP_BUSY_ENV, lbb.CAP_IDLE_ENV, lbb.ESCAPE_ENV):
        monkeypatch.delenv(k, raising=False)
    lbb.reset_for_tests()
    yield
    lbb.reset_for_tests()


def _tree(idle=True, free=39168):
    box = {"free": free}

    def available_size():
        return box["free"]

    return SimpleNamespace(_p0e_decode_idle=idle, token_to_kv_pool_allocator=SimpleNamespace(available_size=available_size, size=1048576))


def test_idle_head_gets_the_idle_cap_in_the_first_refusal_pass():
    """The boot case: head 426176 rows refused with running=0 -- budget of the NEXT pass is the idle cap right away, not the ladder's first step."""
    tree = _tree(idle=True)
    lbb.note_refused("head", need=426176, free=39168)                  # first refusal (age ~0: the ladder would still say 20 ms)
    assert lbb.scaled_budget_ms(tree, "head") == lbb.DEFAULT_CAP_IDLE_MS, lbb.scaled_budget_ms(tree, "head")


def test_running_decode_keeps_the_old_ladder_and_the_busy_cap():
    tree = _tree(idle=False)
    lbb.note_refused("head", need=426176, free=39168)
    assert lbb.scaled_budget_ms(tree, "head") == lbb.budget_ms()       # age < SCALE_AFTER_S: the flat budget, as before


def test_switch_off_is_the_old_ladder_even_idle(monkeypatch):
    monkeypatch.setenv(lbb.IDLE_START_ENV, "0")
    tree = _tree(idle=True)
    lbb.note_refused("head", need=426176, free=39168)
    assert lbb.scaled_budget_ms(tree, "head") == lbb.budget_ms()


def test_expected_rows_at_the_idle_cap_use_the_measured_wall_or_the_floor():
    lbb.note_refused("head", need=426176, free=39168)
    assert lbb.rows_budget_expected("head", idle=True) == int(lbb.DEFAULT_CAP_IDLE_MS / 30.0 * 1000.0)   # nothing measured: 30 ms/1k floor -> 50000 rows
    lbb.N["rows"] = 2000.0                                             # measured wall: 2000 rows in 10 ms -> 5 ms per 1k rows
    lbb.N["rows_ms"] = 10.0
    assert lbb.rows_budget_expected("head", idle=True) == int(1500.0 * 2000.0 / 10.0)


def test_the_gate_lifts_on_the_expected_budget_alone(monkeypatch):
    """free 39168 + expected 50000 >= need 80000 -> lifted although the MEASURED rise is still 0 (the circular boot state)."""
    tree = _tree(idle=True)
    sched = SimpleNamespace(tree_cache=tree, token_to_kv_pool_allocator=tree.token_to_kv_pool_allocator)
    g = RG.RoomGate()
    g.loadback["head"] = {"need": 80000, "last": None, "rise": 0, "tag": -1}
    assert RG._loadback_blocks(g, sched, "head") is None               # lifted by max(rise, expected)
    assert "head" not in g.loadback
    # too little even with the expected figure: held, and the line names the merged budget
    g.loadback["head"] = {"need": 426176, "last": None, "rise": 0, "tag": -1}
    why = RG._loadback_blocks(g, sched, "head")
    assert why is not None and "eviction budget 50000 rows" in why, why


def test_the_measure_line_is_throttled_and_names_the_wall(caplog):
    tree = _tree(idle=True)
    rec = lbb._Pass(20.0)
    w = lbb._Walk(rec, 0.0, avail0=100, rid="head")
    tree.token_to_kv_pool_allocator.available_size = lambda: 3100      # the walk freed 3000 rows
    with caplog.at_level(logging.INFO, logger="flliper.srt.mem_cache.lb_evict_budget"):
        lbb.walk_end(tree, w)
        lbb.walk_end(tree, w)                                          # same rid, seconds later at most -> no second line within 2 s
    lines = [r.getMessage() for r in caplog.records if "PDFLIP-LOADBACK-EVICT" in r.getMessage()]
    assert len(lines) == 1, lines
    assert "requested=" in lines[0] and "evicted=3000" in lines[0] and "backup_wall=" in lines[0], lines[0]
