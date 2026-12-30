# SPDX-License-Identifier: Apache-2.0
"""formhp-peerpost-1028: the peer runtime post books the measured planned-vs-NVML gap; FORMHP-PEER-VRAM witnesses it. CPU only.

formb170g (6f9e1d294, boot_..._1028_224300) NVML, idle, three identical samples: 3080 rank 1 / 2 used 19400 / 19362
MiB, free 656 / 694 MiB, driver reserve 424; FORMHP-LOAD-LEDGER expert_gib=17.229 (139 slots x 48 layers). The plan line
"budget 20.00 GiB = fixed 2.77 + expert space 17.23 -> 139 slots" leaves ~1067 MiB free (the 1-GB corridor + rounding).
formb169 under load: 180 / 202 MiB free (below near-OOM 400). The post was the formb16/18 idle measurement of 26.10.

Pinned (one file, plain pytest, never -n):
  * repro: with the old post the measured idle free (656) misses the 1-GB plan target; with the gap booked the plan buys fewer
    expert slots and the predicted idle free is >= the corridor (red on the line: no gap);
  * MUTANT GUARD (danger direction: the 3080s near OOM again): the post with the gap is never below the old one plus 411;
  * FLLIPER_FORMHP_PEER_POST_GAP=0 = the old post exactly;
  * the FORMHP-PEER-VRAM line names free / allocated / reserved / cached_free / max_reserved.
"""

from __future__ import annotations

import math
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = float(1 << 20)
CARD_MIB = 20480.0
LAYERS = 48
NVML_USED = (19400.0, 19362.0)  # formb170g, rank 1 / 2
NVML_RESERVED = 424.0
EXPERT_MIB_139 = 17.229 * 1024.0  # FORMHP-LOAD-LEDGER expert_gib, 139 slots
CORRIDOR = 1024.0


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_POST_GAP", raising=False)
    yield


def _old_post(monkeypatch) -> float:
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_POST_GAP", "0")
    v = fp.peer_runtime_measured_mib()
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_POST_GAP")
    return v


def _slots(expert_space_mib: float, per_slot_mib: float) -> int:
    return int(math.floor(expert_space_mib / (LAYERS * per_slot_mib)))


def test_repro_formb170g_idle_free_misses_the_corridor_until_the_gap_is_booked(monkeypatch):
    plan_slot = fp.EXPERT_LAYER_BYTES / MIB  # what the plan prices an expert-layer at
    card_slot = EXPERT_MIB_139 / (139 * LAYERS)  # what it holds on the card (FORMHP-LOAD-LEDGER)
    space_old = 17.23 * 1024.0  # "expert space 17.23 -> 139 slots"
    assert _slots(space_old, plan_slot) == 139
    worst_free = min(CARD_MIB - NVML_RESERVED - u for u in NVML_USED)
    assert worst_free == pytest.approx(656.0) and worst_free < CORRIDOR  # the plan target is missed with the old post
    old, new = _old_post(monkeypatch), fp.peer_runtime_measured_mib()
    n_new = _slots(space_old - (new - old), plan_slot)  # the post grows, the expert space shrinks by as much
    assert n_new <= 136
    predicted_free = worst_free + (139 - n_new) * LAYERS * card_slot
    assert predicted_free >= CORRIDOR, (n_new, predicted_free)


def test_mutant_guard_the_post_books_the_measured_gap(monkeypatch):
    old, new = _old_post(monkeypatch), fp.peer_runtime_measured_mib()
    assert new - old == pytest.approx(fp.PEER_RUNTIME_GAP_1028_MIB) and fp.PEER_RUNTIME_GAP_1028_MIB >= 411.0
    assert 656.0 + fp.PEER_RUNTIME_GAP_1028_MIB >= CORRIDOR + 40.0  # the idle shortfall is covered (1067 planned)


def test_switch_off_is_the_old_post(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_POST_GAP", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_PF_BOOK", "0")  # formhp-peeroom-1029: the ring's third blob is booked unless off
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_PFGRAPH", "0")  # formhp-v100set-1110 B4: the 3080 prefill pieces' plan seed (60 MiB) is booked unless the pieces are off
    assert fp.peer_runtime_gap_mib() == 0.0
    # 10.11 re-pin: formhp-pfbal2-1031 (43a062a42) raised FLLIPER_FORMHP_PEER_COLD_WAVE 32 -> 64, so the booked cold ring
    # grows by (64 - 32) x 2 blobs x 2.6367 MiB = +168.75 MiB: 1563.1 (formb169 line 1.527 GiB, wave 32) -> 1731.9 MiB.
    # With the gap, the ring's third blob (PF_BOOK) and the v100set pieces seed (PFGRAPH) switched off, the wave is the
    # only moved term.
    assert fp.peer_runtime_measured_mib() == pytest.approx(1731.9, abs=0.5)


def test_the_cold_ring_wave_explains_1563_to_1732(monkeypatch):
    """43a062a42 (formhp-pfbal2-1031): wave 32 -> 64 is the whole move of the switch-off post since the 1563.1 pin."""
    for k in ("FLLIPER_FORMHP_PEER_POST_GAP", "FLLIPER_FORMHP_PEER_PF_BOOK", "FLLIPER_FORMHP_PEER_PFGRAPH"):
        monkeypatch.setenv(k, "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD_WAVE", "32")
    at32 = fp.peer_runtime_measured_mib()
    assert at32 == pytest.approx(1563.1, abs=0.5)  # formb169 "peer_runtime_gib = 1.527"
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD_WAVE", "64")
    at64 = fp.peer_runtime_measured_mib()
    assert at64 - at32 == pytest.approx(168.75, abs=0.1)  # 32 more rows x 2 blobs x 2.6367 MiB
    assert at64 == pytest.approx(1731.9, abs=0.5)


def test_the_peer_vram_line():
    from flliper.srt.formhp_cardload import vram_line

    line = vram_line("peer1", 1, free_mib=656.0, total_mib=20055.0, allocated_mib=19100.0, reserved_mib=19300.0,
                     max_reserved_mib=19700.0)
    for k in ("FORMHP-PEER-VRAM card=peer1 rank=1", "free_mib=656", "allocated_mib=19100", "reserved_mib=19300",
              "cached_free_mib=200", "max_reserved_mib=19700"):
        assert k in line
