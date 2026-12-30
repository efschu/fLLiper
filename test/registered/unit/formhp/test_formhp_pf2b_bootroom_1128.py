# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-bootroom-1128 (307): the boot capture of a V100 stage takes the room it lacks from the card's own residents.

Z1D79 + g25ur38: "BOOT-CAPTURE-VRAM check: stage needs 4202 MiB ..., free 4421 MiB /
4439 MiB, near-OOM floor 400 MiB -> REFUSED" on the v100b -- the card held 3425 residents (9.0 GiB). An EPISODE takes its room from the tail's residents
((246): released on the card, home from its own form copies); the capture at the boot refused instead."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pf2b_bootcapture_pf5c_1113 as BC  # noqa: E402
import test_formhp_pf2b_v100yield_1126 as Y26  # noqa: E402
from flliper.srt import formhp_pf2b_compute_1cat as C1  # noqa: E402
from flliper.srt import formhp_pf2b_v100yield as VY  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat as ING  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

env = Y26.env                      # the fake driver of the lender's world (autouse there)
PER = 100 << 20                    # one resident gives 100 MiB back in these tests


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(VY.BOOT_ROOM_ENV, raising=False)
    VY.reset_for_tests()
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)
    yield
    VY.reset_for_tests()
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)


def _card(env, form=None):
    """Two layers, residents in slots 0..5 (layer 0) and 0..3 (layer 1); the highest slots hold the LIVE ones."""
    res = {0: {s: (100 + s, ING.LIVE if s >= 4 else ING.LANDED) for s in range(6)}, 1: {s: (200 + s, ING.LIVE) for s in range(4)}}
    w = Y26._world(env, res, form=form)
    VY.register_card(w.lend.yielder, w.ing)
    return w


def _occupied(w):
    return {L: sorted(int(s) for s in range(Y26.CAP) if w.ing.state[L][s] in (ING.LANDED, ING.LIVE)) for L in (0, 1)}


def test_307_the_highest_residents_leave_until_the_lack_is_covered_and_come_home_into_their_slots(env):
    w = _card(env)
    logs = []
    away = VY.boot_room(250 << 20, logs.append, per_expert_bytes=PER)       # 250 MiB lack = 3 residents: one a layer is 2, two a layer is 4
    assert {l: [o[0] for o in v] for l, v in away.items()} == {0: [4, 5], 1: [2, 3]}
    assert _occupied(w) == {0: [0, 1, 2, 3], 1: [0, 1]}
    assert all(w.ing.state[0][s] == ING.LENT for s in range(4, Y26.CAP)), "the freed slots are LENT: no LAND of the heat exchange may pick one meanwhile"
    assert any("BOOT-ROOM: 4 resident(s)" in l for l in logs), logs
    assert VY.boot_home(away, logs.append) == ""
    assert _occupied(w) == {0: [0, 1, 2, 3, 4, 5], 1: [0, 1, 2, 3]}
    assert [int(w.ing.owner[0][s]) for s in (4, 5)] == [104, 105] and [int(w.ing.owner[1][s]) for s in (2, 3)] == [202, 203], "each one in ITS slot"
    assert w.ing.state[0][4] == ING.LIVE and w.ing.state[0][5] == ING.LIVE and w.ing.state[1][3] == ING.LIVE, "published where it was"
    assert all(w.ing.state[0][s] == ING.FREE for s in range(6, Y26.CAP)), "the headroom above them is FREE again"
    assert any("are home" in l for l in logs), logs


def test_307_a_resident_without_a_form_copy_keeps_everyone_and_the_refusal_stands(env):
    w = _card(env, form=Y26._Form(missing={(1, 203)}))
    logs = []
    before = _occupied(w)
    assert VY.boot_room(150 << 20, logs.append, per_expert_bytes=PER) == {}
    assert _occupied(w) == before and not w.calls["release"], "nobody left"
    assert any("cannot yield" in l and "refusal stands" in l for l in logs), logs


def test_307_switch_off_no_yielder_and_no_lack_take_nobody(env, monkeypatch):
    w = _card(env)
    assert VY.boot_room(0, lambda m: None, per_expert_bytes=PER) == {}
    monkeypatch.setenv(VY.BOOT_ROOM_ENV, "0")
    assert VY.boot_room(150 << 20, lambda m: None, per_expert_bytes=PER) == {}
    monkeypatch.delenv(VY.BOOT_ROOM_ENV)
    VY.reset_for_tests()                      # no card registered (a 3080, the 5090, a V100 without a form store)
    logs = []
    assert VY.boot_room(150 << 20, logs.append, per_expert_bytes=PER) == {} and any("no yielder" in l for l in logs)
    assert not w.calls["release"]


def test_307_a_card_with_too_few_residents_keeps_them(env):
    w = _card(env)
    logs = []
    assert VY.boot_room(2000 << 20, logs.append, per_expert_bytes=PER) == {}       # 20 residents needed, 10 on the card
    assert not w.calls["release"] and any("the capture's refusal stands" in l for l in logs)


def _capture_with_free(free_seq, w):
    ops = BC.B.SpyOps()
    ad = BC.B.FakeAdapter(ops)
    ops.adapter = ad
    ops.gpool = 160 << 20
    logs = []
    seq = list(free_seq)
    bs = C1.boot_capture(None, BC.T.spec_dict(), adapter=ad, vmm=lambda: (True, ""), ops=ops, factory=lambda sp, slot: BC.T.ToyParts(ops), dev=torch.device("cpu"),
                         logf=logs.append, free_fn=lambda: seq.pop(0) if len(seq) > 1 else seq[0])
    return bs, logs


def test_307_the_boot_capture_takes_its_room_and_the_residents_are_home_when_it_returns(env, monkeypatch):
    w = _card(env)
    monkeypatch.setattr(VY, "PER_EXPERT_B", PER)
    need = None

    def probe(st, dv, free_fn, logf):            # the stage's need, read once from the check itself
        nonlocal need
        need = int(st.planned_bytes()) + C1.boot_graph_reserve_bytes(st)
        raise C1.VramRefused(need, 0)

    monkeypatch.setattr(C1, "boot_capture_vram_check", probe)
    assert _capture_with_free([0], w)[0] is None and need is not None
    monkeypatch.undo()
    monkeypatch.setattr(VY, "PER_EXPERT_B", PER)
    VY.reset_for_tests()
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)
    w = _card(env)
    floor = C1.NEAR_OOM_FLOOR_MIB << 20
    short = need + floor - (150 << 20)            # 150 MiB under what the capture needs above the floor
    bs, logs = _capture_with_free([short, need + floor + (300 << 20)], w)
    assert bs is not None, logs
    assert any("-> REFUSED" in l for l in logs) and any("-> fits" in l for l in logs), logs
    assert any("BOOT-ROOM:" in l and "gave their slots up" in l for l in logs) and any("are home" in l for l in logs), logs
    assert any("BOOT-CAPTURE ok" in l for l in logs), logs
    assert _occupied(w) == {0: [0, 1, 2, 3, 4, 5], 1: [0, 1, 2, 3]}, "every resident is back in its slot when the capture returns"
    assert w.calls["release"] and len(w.calls["ingest"]) == sum(len(es) for _l, es in w.calls["release"])


def test_307_without_residents_to_give_the_capture_is_refused_as_before(env):
    VY.reset_for_tests()                          # no card registered
    bs, logs = _capture_with_free([1 << 20], None)
    assert bs is None and any("BOOT-CAPTURE refused" in l and "reason=vram" in l for l in logs), logs
