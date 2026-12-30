# SPDX-License-Identifier: Apache-2.0
"""formhp-kvsteer-1028 FORMHP-KV-DOWN steer: while a KV shrink is blocked, new pages come from below the wanted stage. CPU only.

formb154 (boot_weg2_dkrnfnvfp4bbar1sw310281731_b9ac7eed6d_1028_173136.D.log) after ~20 min of agent load: 18 passes
``FORMHP-KV-DOWN pass 131072->72768 floor 131072->131072 ... locked/kept 15616`` for a ~26k need
(``KVPLATZ census used=25705``). The running streams' prefixes above the wanted stage were re-locked turn after turn, and
their new pages kept coming from the free ids above (the allocator cap stayed at the mapped stage): the stage held 131072,
the 5090 kept ~528 expert slots fewer, bs6 53.7 ms/round against 36.1 on a fresh boot under the same probe.

Pinned:
  * repro: a shrink blocked by a locked node above the wanted stage caps new pages at the wanted stage (room below);
  * no free room below but a secured cached leaf there: it is demoted first, then the cap goes down;
  * no room below at all: the cap stays at the mapped stage, named (``steer-skip``) -- never a refusal or a stall;
  * the room below runs out while steered: the cap goes back to the mapped stage (``steer off``);
  * the blocked node ends: the shrink goes through, the steer ends with it;
  * switch FLLIPER_FORMHP_KV_DOWN_STEER=0: the old form (cap at the mapped stage).
"""

from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_ks_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KD = _sibling("test_formhp_kvdown_1028")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_EVERY_S", "0")
    # 4541d6c3f (29.10. KV-Start 4096): the demand air shrinks an idle machine to the first stage; this file pins the static air of 26.10.
    monkeypatch.setenv("FLLIPER_FORMHP_KV_AIR_DEMAND", "0")
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


TOP = 7000


def _free_pages(self):
    """The fake allocator's free list: every id of the pool no node and no running round holds (a demoted leaf's ids come
    back, as the real allocator's release list)."""
    taken = getattr(self, "taken", set())
    return torch.tensor([i for i in range(1, TOP + 1) if i not in self.live and i not in taken], dtype=torch.int64)


def _blocked(monkeypatch, *, a_locked=False, a_range=range(1, 501)):
    """A (cached, low ids) + B (901..3500, a running request holds it): the shrink stays pending at 4000 -- the machine
    wants stage 2000 (one stage step above the need), B's pages above it hold the floor."""
    monkeypatch.setattr(KD._Alloc, "free_pages", property(_free_pages), raising=False)
    w, t, caps, alloc, tree, s = KD._setup(monkeypatch)
    a = tree.add("A", a_range, t=1.0)
    b = tree.add("B", range(901, 3501), t=2.0)
    b.component_data[0].lock_ref = 1
    if a_locked:
        a.component_data[0].lock_ref = 1
    tree.refresh()
    return w, t, caps, alloc, tree, s, a, b


def test_repro_formb154_new_pages_go_below_the_wanted_stage_while_the_shrink_is_blocked(monkeypatch, caplog):
    w, t, caps, alloc, tree, s, a, b = _blocked(monkeypatch)  # free: 501..900 and 3501..7000
    with caplog.at_level(logging.INFO):
        KD._finish_and_idle(s, t, w)
    assert w.ex.tokens == 4000 and s._formhp_mem_sched.pending is not None  # B (locked) holds the shrink at 4000
    # before: the cap stayed at the mapped stage (4000) -- the next turn's pages came from 3501..4000 again
    assert caps[-1] == 2000, caps[-6:]
    assert any("FORMHP-KV-DOWN steer 4000->2000" in r.getMessage() for r in caplog.records)
    assert not a.evicted  # the room below was free already: nothing demoted for it


def test_a_secured_cached_leaf_below_is_demoted_for_the_room(monkeypatch, caplog):
    w, t, caps, alloc, tree, s, a, b = _blocked(monkeypatch, a_range=range(1, 901))
    alloc.taken = set(range(3501, 4001)) | set(range(1, 2001))  # nothing free below 2000 but A's own ids
    alloc.taken -= set(range(1, 901))
    with caplog.at_level(logging.INFO):
        KD._finish_and_idle(s, t, w)
    assert "A" in tree.evicted_ids and a.backuped  # demoted (L2 copy kept), not dropped
    assert caps[-1] == 2000
    assert any(" steer " in r.getMessage() and "->2000" in r.getMessage() and "demoted below 900" in r.getMessage()
               for r in caplog.records)


def test_no_room_below_keeps_the_cap_at_the_mapped_stage_named(monkeypatch, caplog):
    w, t, caps, alloc, tree, s, a, b = _blocked(monkeypatch, a_locked=True, a_range=range(1, 901))
    alloc.taken = set(range(901, 2001))  # the running rounds hold the rest below 2000; A is locked
    with caplog.at_level(logging.INFO):
        KD._finish_and_idle(s, t, w)
    assert caps[-1] == 4000 and 2000 not in caps  # new pages may land above: allowed, never refused
    assert any("steer-skip 4000->2000" in r.getMessage() for r in caplog.records)
    assert not a.evicted


def test_room_below_running_out_turns_the_steer_off(monkeypatch, caplog):
    w, t, caps, alloc, tree, s, a, b = _blocked(monkeypatch, a_locked=True)
    alloc.taken = set(range(2001, TOP + 1)) - alloc.live  # the free list holds only the ids below 2000 (cap engaged)
    KD._finish_and_idle(s, t, w)
    assert caps[-1] == 2000
    alloc.taken = set(range(1, TOP + 1))  # the decode rounds took the room below; A is locked: nothing to demote there
    with caplog.at_level(logging.INFO):
        ke.scheduler_tick(s)
    assert caps[-1] == 4000
    assert any("steer off 4000->2000" in r.getMessage() for r in caplog.records)


def test_the_steer_ends_with_its_shrink(monkeypatch):
    w, t, caps, alloc, tree, s, a, b = _blocked(monkeypatch)
    KD._finish_and_idle(s, t, w)
    assert caps[-1] == 2000
    kd = s._formhp_mem_sched._formhp_kv_down
    assert kd.steer is not None
    b.component_data[0].lock_ref = 0  # the turn ended: B is a cached leaf now, the next pass demotes it
    tree.refresh()
    KD._finish_and_idle(s, t, w, rounds=1)
    assert w.ex.tokens < 4000 and kd.steer is None and "B" in tree.evicted_ids


def test_switch_off_keeps_the_old_form(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_STEER", "0")
    w, t, caps, alloc, tree, s, a, b = _blocked(monkeypatch)
    KD._finish_and_idle(s, t, w)
    assert caps[-1] == 4000 and 2000 not in caps
