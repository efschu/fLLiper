# SPDX-License-Identifier: Apache-2.0
"""formhp-mailoverflow-1028: a 5090 <-> 3080 half whose BAR1 lane is full spills into the host-RAM mailbox. CPU only.

formb169 (1b67d81a2): every cascade job hit host<->peer=64 = 2 x 32 BAR1 slots ('formhp-swap', 32 DOWN + 32 UP per 3080),
deferred up to 1411, while the host-RAM mailbox (193 slots per seat and direction) carried only the CPU moves. Basalt keeps
its swap spares in RAM (generate.cpp:4389: adapt_swaps x kSatBoost x blob).

Pinned (one file, plain pytest, never -n):
  * half_lane: BAR1 while the plan's lanes are on and the seat's BAR1 count is below its slots, else the mailbox; without
    the overflow a full lane keeps asking BAR1 (the admission then refuses = deferred, the old form); lanes off = mailbox;
  * repro formb169: 100 host<->peer pairs per 3080 -- the old rule admits 32 per seat, the overflow 32 + the mailbox's room;
  * MUTANT GUARD (danger direction: the build splits a job differently from its admission -> the build's cap check raises
    and kills the job): for any admitted sequence the build's per-seat split equals the admission's counts and stays
    within every lane's cap; admission and build both route through half_lane (source check);
  * FLLIPER_FORMHP_SWAP_MAIL_OVERFLOW=0 = the old form.
"""

from __future__ import annotations

import inspect
import os
import random

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

BAR, MAIL = 32, 193  # formb169: BAR1 slots per 3080 and direction, mailbox slots_per_peer


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_MAIL_OVERFLOW", raising=False)
    yield


def test_half_lane_table():
    hl = sc.half_lane
    assert hl("down", True, True, 0, BAR, True) == "bdown"
    assert hl("down", True, True, BAR, BAR, True) == "down"  # full: the mailbox
    assert hl("down", True, True, BAR, BAR, False) == "bdown"  # old form: asks BAR1, the cap refuses
    assert hl("up", True, True, 5, BAR, True) == "bup"
    assert hl("up", False, True, 0, BAR, True) == "up"  # CPU <-> 3080: always the mailbox
    assert hl("down", True, False, 0, 0, True) == "down"  # lanes off (p2pcheck fallback): the mailbox


def _admit(pairs, overflow, cpu_down=0, cpu_up=0):
    """admit_lanes as _plan_compute does it for ONE seat: each pair = a 3080 expert up to the 5090 + a 5090 expert down."""
    caps = {"down": MAIL, "up": MAIL, "bdown": BAR, "bup": BAR}
    used = {"down": cpu_down, "up": cpu_up, "bdown": 0, "bup": 0}
    taken = []
    for _ in range(pairs):
        need = dict.fromkeys(caps, 0)
        need[sc.half_lane("down", True, True, used["bdown"] + need["bdown"], caps["bdown"], overflow)] += 1
        need[sc.half_lane("up", True, True, used["bup"] + need["bup"], caps["bup"], overflow)] += 1
        if any(used[k] + n > caps[k] for k, n in need.items() if n):
            continue  # deferred
        for k, n in need.items():
            used[k] += n
        taken.append(need)
    return taken, used


def _build(n_host_down, n_host_up, overflow):
    nb = {}
    for _ in range(n_host_down):
        lane = sc.half_lane("down", True, True, nb.get("bdown", 0), BAR, overflow)
        nb[lane] = nb.get(lane, 0) + 1
    for _ in range(n_host_up):
        lane = sc.half_lane("up", True, True, nb.get("bup", 0), BAR, overflow)
        nb[lane] = nb.get(lane, 0) + 1
    return nb


def test_repro_formb169_a_full_bar1_lane_spills_into_the_mailbox_instead_of_deferring():
    old, _ = _admit(100, overflow=False)
    assert len(old) == BAR  # 32 per 3080 = the 64 host<->peer of every formb169 job, the rest deferred
    new, used = _admit(100, overflow=True, cpu_down=40, cpu_up=40)
    assert len(new) == 100 and used["bdown"] == used["bup"] == BAR and used["down"] == used["up"] == 40 + 68
    full, used = _admit(400, overflow=True, cpu_down=40, cpu_up=40)
    assert len(full) == BAR + MAIL - 40 and used["down"] == MAIL  # the mailbox's cap still bounds the job


@pytest.mark.parametrize("seed", range(20))
def test_mutant_guard_the_build_splits_as_admitted_and_within_the_caps(seed):
    rnd = random.Random(seed)
    for overflow in (True, False):
        pairs, cd, cu = rnd.randint(0, 300), rnd.randint(0, 150), rnd.randint(0, 150)
        taken, used = _admit(pairs, overflow, cd, cu)
        nb = _build(len(taken), len(taken), overflow)
        assert nb.get("bdown", 0) == used["bdown"] and nb.get("bup", 0) == used["bup"]
        assert nb.get("down", 0) + cd == used["down"] and nb.get("up", 0) + cu == used["up"]
        assert nb.get("bdown", 0) <= BAR and nb.get("down", 0) + cd <= MAIL


def test_admission_and_build_both_route_through_half_lane():
    src = inspect.getsource(sc)
    a = src.index("def admit_lanes(prog: PairProgram)")
    adm = src[a:src.index("used[s][k] += n", a)]
    assert adm.count("half_lane(") == 2 and "mail_overflow_on()" in adm
    bld = src[src.index("for it in dn:  # formhp-p2p-1026"):][:1400]
    assert bld.count("half_lane(") == 2 and "job.mail_overflow = ov_n" in bld


def test_switch_off(monkeypatch):
    assert sc.mail_overflow_on() is True
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MAIL_OVERFLOW", "0")
    assert sc.mail_overflow_on() is False
