# SPDX-License-Identifier: Apache-2.0
"""formhp-ackhold-1126 (241): a pass held for a record's ACK without a decode is bounded, and the peers are rung at that hold.

WIEDERKEHREND (the class of haenger-7xb3-1109). Z1D43 (9ab28fbcc5), the third 206k request in a row: "CHUNK-ROOM host expert slots give 6858 MiB
(was 2396) ... -> ElasticRefused: the last table record is not acked by both peers yet (COMMIT record 1817 sent 2427 ms ago, unacked seat(s) [0, 1])",
"VRAMHAUS card=0 ev=room_refused kind=ack-commit decode_live=0 n=1 ... entscheidung=Pass wartet grund=record-acked: 0 von 1342597 ms (schmale Pässe für den
Rest), kommt per Ereignis ohne Runde" -- no request was served ("ACK-LAT record 1817 COMMIT: ... seat0=1345235.3, seat1=1345233.8, seat2=2.3,
seat3=2.2", "ev=room_granted kind=ack-commit span_ms=1343466 refusals=2 held_passes=1"): the 3080 peers sat blocked in the host's IDLE and nobody rang them."""

import pytest

from flliper.srt import formhp_peerwake as PW
from flliper.srt import formhp_vram_haus as VH
from flliper.srt.managers.scheduler_components import idle_sleeper as IS

REST = 206478          # the rest of the request at the refusal
NARROW_MS = 416.0      # 1342597 ms / ceil(206478 / 64) = the boot's measured 64-row pass


@pytest.fixture
def haus(monkeypatch):
    monkeypatch.delenv(VH.ACK_HOLD_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMHAUS_PHYS_HOLD_MS", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", raising=False)
    VH.reset_for_tests()
    VH._LOG.keep_lines = 300
    VH._LOG.lines.clear()
    VH.ACK_HOLD_STATS.update(capped=0, rung=0)
    h = VH.arm(0, 32607.0)
    h.measure(free_mib=712.0, src={"frei": "test"})
    for _ in range(max(1, int(VH.WAIT_MIN_SAMPLES))):
        h._passes.append([0.0, 64, NARROW_MS, False])        # the boot measured its narrow passes; no span of the kind, no re-lend yet
    rung = []
    monkeypatch.setattr(VH, "ack_hold_ring", lambda kind: rung.append(str(kind)) or True)
    yield h, rung
    VH.reset_for_tests()


def test_241_the_cap_is_a_pure_rule(monkeypatch):
    monkeypatch.delenv(VH.ACK_HOLD_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMHAUS_PHYS_HOLD_MS", raising=False)
    assert VH.ack_hold_ms() == VH.phys_hold_ms() == 3000.0
    assert VH.ack_hold_cap("ack-commit", False, 1342597.0) == 3000.0
    assert VH.ack_hold_cap("ack", False, 1342597.0) == 3000.0
    assert VH.ack_hold_cap("ack-land", False, 10973.0) is None          # a V100 LAND is work in flight (3992 ms at the device): its measured bound stays
    assert VH.ack_hold_cap("ack-commit", False, 507.0) is None          # a measured span below the cap stays what it is
    assert VH.ack_hold_cap("ack-commit", True, 1342597.0) is None       # a decode runs: its rounds bring the ack, the decode never waits
    assert VH.ack_hold_cap("victims", False, 11333.0) is None           # a relocation in flight has its own measured bound
    assert VH.ack_hold_cap("ack-commit", False, None) is None
    monkeypatch.setenv(VH.ACK_HOLD_ENV, "500")
    assert VH.ack_hold_cap("ack-commit", False, 1342597.0) == 500.0
    monkeypatch.setenv(VH.ACK_HOLD_ENV, "0")
    assert VH.ack_hold_cap("ack-commit", False, 1342597.0) is None      # the switch: as before


def test_241_the_hold_of_z1d43_ends_after_the_cap_not_after_22_minutes(haus):
    h, rung = haus
    wait, bound, why = h.room_refused("ack-commit", False, t=100.0, rest_rows=REST)
    assert wait is True and bound == 3000.0
    assert "Quittungs-Haltegrenze" in why and "schmale Pässe für den Rest" in why and "kommt per Ereignis ohne Runde" in why
    assert "0 von 3000 ms" in why
    assert VH.ACK_HOLD_STATS["capped"] == 1 and h.counters.get("wait_ack_capped") == 1
    assert rung == ["ack-commit"]                                       # (A): the event the hold waits for is asked for
    assert h._wait_ep["hold_until"] == pytest.approx(103.0)             # = the scheduler's HAUS_HOLD deadline
    wait2, _b2, why2 = h.room_refused("ack-commit", False, t=103.2, rest_rows=REST)
    assert wait2 is False and "überschritten" in why2                    # the narrow pass runs: it is the round that makes the peers look
    assert rung == ["ack-commit"]                                       # no ring for a pass that is not held


def test_241_switch_off_is_the_old_bound(haus, monkeypatch):
    h, rung = haus
    monkeypatch.setenv(VH.ACK_HOLD_ENV, "0")
    wait, bound, why = h.room_refused("ack-commit", False, t=100.0, rest_rows=REST)
    assert wait is True and bound == pytest.approx(NARROW_MS * 3227)    # 1342432 ms: the 22 minutes of the device
    assert "Quittungs-Haltegrenze" not in why and VH.ACK_HOLD_STATS["capped"] == 0
    assert rung == ["ack-commit"]                                       # the ring is not part of the cap


def test_241_a_live_decode_keeps_its_hold_and_rings_nothing(haus):
    h, rung = haus
    wait, bound, why = h.room_refused("ack-commit", True, t=100.0, rest_rows=REST)
    assert wait is True and bound > 3000.0 and "Decode läuft weiter" in why
    assert rung == [] and VH.ACK_HOLD_STATS["capped"] == 0


def test_241_the_ring_says_ctrl_and_asks_the_ack_ring(monkeypatch):
    said = []
    monkeypatch.setattr(PW, "ring_ctrl", lambda: said.append("ctrl"))
    asked0 = int(IS.RING_ASAP_STATS["asked"])
    old = IS._RING_ASAP[0]
    VH.ACK_HOLD_STATS.update(capped=0, rung=0)
    try:
        assert VH.ack_hold_ring("ack-commit") is True
        assert said == ["ctrl"]                                         # a peer BLOCKED in the host's IDLE looks at its inbox again
        assert IS._RING_ASAP[0] == "haus_hold_ack-commit"               # a peer ARMED for a round that does not come hears IDLE at the next no-batch iteration
        assert int(IS.RING_ASAP_STATS["asked"]) == asked0 + 1 and VH.ACK_HOLD_STATS["rung"] == 1
    finally:
        IS._RING_ASAP[0] = old


def test_241_a_failing_ring_never_breaks_the_decision(monkeypatch):
    def boom():
        raise OSError("no ringer")

    monkeypatch.setattr(PW, "ring_ctrl", boom)
    assert VH.ack_hold_ring("ack-land") is False


def test_241_a_land_ack_keeps_its_bound_and_is_not_rung(haus):
    h, rung = haus
    wait, bound, why = h.room_refused("ack-land", False, t=100.0, rest_rows=2816)
    assert wait is True and bound == pytest.approx(NARROW_MS * 44)      # the narrow passes for the rest, as before (no re-lend measured here)
    assert "Quittungs-Haltegrenze" not in why and rung == [] and VH.ACK_HOLD_STATS["capped"] == 0
