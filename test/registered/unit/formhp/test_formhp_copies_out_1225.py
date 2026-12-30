# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225: a copy out of the RAM that still stands in the copy thread's line when lent rows are given back (formhp_ram_refill.copies_out, formhp_lend_vmm.VmmLendArena.set_rows). The fence of the
unmap waits for what the card has been given, not for the line: the copy would come behind it, onto the replacement page -- or onto the expert who got the row next by another way."""
import threading
import time
import types

import pytest
import torch
from test_formhp_k48_lend_vmm_1221 import _arena
from test_formhp_lend_lost_1225 import CPU, LR, _flight, card, world  # noqa: F401

from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_ram_refill as RF
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


@pytest.fixture
def line(monkeypatch):
    """The real copy thread, a slow copy at the head of its line."""
    monkeypatch.delenv(RF.COPY_THREAD_ENV, raising=False)
    monkeypatch.setitem(RF._COPIER, "pool", None)
    pool, gate = RF._copier(), threading.Event()
    pool.submit(gate.wait, 10)
    yield pool, gate
    gate.set()
    pool.shutdown(wait=True)


def _give_back(a, k):
    box = {}
    th = threading.Thread(target=lambda: box.update(rc=a.set_rows(k)), daemon=True)
    th.start()
    return th, box


def test_the_rows_go_behind_the_copies_that_stand_in_line(line):
    """MUTANT (no copies_out): released at once, the copy runs into rows that are gone."""
    pool, gate = line
    vf, a = _arena()
    assert a.set_rows(12) == 0
    seen = []
    pool.submit(lambda: seen.append(len(vf.releases)))                             # an expert on his way into a lent row
    th, box = _give_back(a, 10)
    time.sleep(0.2)
    assert th.is_alive() and not vf.releases and a.rows_on == 12
    gate.set()
    th.join(5)
    assert box == {"rc": 0} and seen == [0] and len(vf.releases) == 1 and a.rows_on == 10


def test_a_late_copy_never_lands_on_the_next_owner_of_its_row(line):
    """Back and out again while the copy stands in line; the row's next expert comes card to card, not through this thread. MUTANT: his row holds the other one's bytes, and every check of the switch says yes."""
    pool, gate = line
    _vf, a = _arena()
    assert a.set_rows(12) == 0
    row = torch.zeros(4)
    pool.submit(lambda: row.fill_(1.0))                                            # expert 1, his group is dropped by the give-back
    th, _box = _give_back(a, 10)
    time.sleep(0.05)
    threading.Timer(0.2, gate.set).start()
    th.join(5)
    assert a.set_rows(12) == 0
    row.fill_(2.0)                                                                 # expert 2, and he is switched
    pool.submit(int).result(5)
    assert row.tolist() == [2.0] * 4


def test_a_thread_that_does_not_come_through_keeps_the_rows(line, monkeypatch, caplog):
    vf, a = _arena()
    a.set_rows(12)
    monkeypatch.setattr(RF, "copies_out", lambda real=RF.copies_out: real(0.05))
    assert a.set_rows(10) == 3 and a.rows_on == 12 and not vf.releases and "did not issue its copies" in caplog.text


def test_nothing_to_wait_for(monkeypatch):
    monkeypatch.setitem(RF._COPIER, "pool", None)                                  # the switch is off, or no expert came out of the RAM yet
    t0 = time.perf_counter()
    assert RF.copies_out() and time.perf_counter() - t0 < 0.05


def test_the_rows_stay_until_a_copy_on_its_way_into_them_has_landed(world):  # noqa: F811
    """Whoever carries it -- the copy thread, or the swap engine's lane card to card, which nothing else would wait for. MUTANT (no copies_above): unmapped under the copy."""
    w = world
    w.z.grow(7)
    done = [False]
    f = _flight(w, 60, 44 + 6)
    f.rows, f.loads = [(0, 0, 44 + 6)], [BX._Load("host", event=types.SimpleNamespace(query=lambda: done[0]), key=(0, 60))]
    w.drv._bufswap = w.h
    assert LR._back_step(w.z, w.drv, 5, "a prefill waits") == "busy" and w.z.lent_levels() == 7
    assert LR._back_step(w.z, w.drv, 7, "a prefill waits") == "busy"               # (a drain keeps the cut it set out for)
    done[0] = True
    assert LR._back_step(w.z, w.drv, 5, "a prefill waits") == "done" and w.z.lent_levels() == 5
    assert w.h.switch([f]) == 0 and w.drv.executor.tables.tier_of[0, 60] == CPU    # and its group is dropped (LEND-LOST)
    w.z.grow(7)
    done[0] = False
    f = _flight(w, 61, 44 + 1)
    f.rows, f.loads = [(0, 0, 44 + 1)], [BX._Load("host", event=types.SimpleNamespace(query=lambda: done[0]), key=(0, 61))]
    assert LR._back_step(w.z, w.drv, 5, "a prefill waits") == "done"               # a copy below the cut is in nobody's way
