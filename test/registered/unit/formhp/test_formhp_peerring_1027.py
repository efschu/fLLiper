# SPDX-License-Identifier: Apache-2.0
"""formhp-peerring-1027: a 3080's cold ring grows above the host's wave from VRAM above the 1-GB plan line, never below it.

formb88 (066efe0f43, boot_..._1027_083141): FORMHP-PFBAL cap_bound=19..48 of 48 windows (each 3080 at its 32-row cap; the
ring was the HOST's FLLIPER_FORMHP_COLD_STREAM_WAVE, formhp_construct.py) while FORMHP-PREFILLCLOCK rank=1 waited 1892 of
2437 ms; target 27.10.: 3080s > 85 % in prefill. A peer window holds raw(l) + Marlin(l) + raw(l+1
prefetch) ~ 3 x n x blob, so the extra rows come only out of the card's VRAM above the plan line (~1 GB free
is the PLAN target, the hard line is < 400 MiB); live formb88 had 664-764 MiB free. Decision 27.10.: the
ring BORROWS from the 3080's expert slots in prefill (CHUNK-ROOM pattern) through the VRAM agent's per-card API lend(mib, why)
/ give_back(why) (formhp_card_lend; until installed a stand-in grants only room above the plan line).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

BLOB = 2764800
MIB = 1 << 20


def _ex(free_mib, ring_max=64, wave=32):
    sh = PC.create_local({"layers": 2, "rows": 128, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20,
                          "expert_bytes": BLOB})
    ex = PC.PeerColdExecutor(sh, 0, device="cpu", wave=wave, stager=lambda layer, rows: (None, len(rows), 0),
                             ring_max=ring_max)
    ex.mem_fn = lambda: int(free_mib * MIB)
    return ex, sh


class _Lender:
    """The VRAM agent's API (lend(mib, why) / give_back(why)), granting what it is asked."""

    def __init__(self, cap_mib=1 << 30):
        self.cap, self.lent, self.calls = cap_mib, 0, []

    def lend(self, mib, why=""):
        got = min(int(mib), self.cap - self.lent)
        self.lent += got
        self.calls.append(("lend", mib, got, why))
        return got

    def give_back(self, why=""):
        n, self.lent = self.lent, 0
        self.calls.append(("give_back", n, why))
        return n


@pytest.fixture
def lender():
    from flliper.srt import formhp_card_lend as CL

    lend = _Lender()
    CL.install(lend)
    yield lend
    CL.install(None)


def _round(ex, rows):
    ex.stage_copy(0, list(range(rows)))
    return ex.update_ring()


def test_formb88_without_the_api_the_stand_in_grants_nothing_below_the_plan_line():
    ex, sh = _ex(free_mib=764)
    assert _round(ex, 32) == 32 and sh.stats[ex.card, PC.ST_CAP] == 32 and ex.lent_mib == 0


def test_the_stand_in_grants_only_room_above_the_plan_line_and_the_booked_wave():
    per = 3 * BLOB / MIB
    ex, _sh = _ex(free_mib=PC.PEER_RING_PLAN_LINE_MIB + 32 * per + 10 * per + 1)
    assert _round(ex, 32) == 42


def test_a_capped_round_lends_the_ring_up_and_a_short_round_gives_it_back(lender):
    ex, sh = _ex(free_mib=0)
    assert _round(ex, 20) == 32 and lender.calls == []  # the ring was not full: no loan
    assert _round(ex, 32) == 64 and sh.stats[ex.card, PC.ST_CAP] == 64
    assert lender.calls[0][0] == "lend" and lender.calls[0][1] == -(-32 * 3 * BLOB // MIB)
    assert _round(ex, 40) == 64 and len(lender.calls) == 1  # within the grown ring: kept
    assert _round(ex, 10) == 32 and lender.calls[-1][0] == "give_back" and ex.lent_mib == 0


def test_a_partial_grant_grows_the_ring_by_what_it_pays(lender):
    lender.cap = int(10 * 3 * BLOB / MIB) + 1
    ex, _sh = _ex(free_mib=0)
    assert _round(ex, 32) == 42


def test_the_loan_goes_back_when_no_prefill_round_came_for_the_linger(lender):
    ex, _sh = _ex(free_mib=0)
    _round(ex, 32)
    ex.idle_tick(linger_s=5.0)
    assert ex.ring == 64  # the linger holds it between chunks
    ex._last_round_t -= 6.0
    ex.idle_tick(linger_s=5.0)
    assert ex.ring == 32 and lender.lent == 0


def test_staging_accepts_the_max_ring_and_refuses_beyond_it():
    ex, _sh = _ex(free_mib=0)
    assert ex.stage_copy(0, list(range(64))) is not None
    with pytest.raises(ValueError):
        ex.stage_copy(0, list(range(65)))


def test_env_default_max_is_64(monkeypatch):
    assert PC.peer_ring_max() == 64
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD_RING", "48")
    assert PC.peer_ring_max() == 48
