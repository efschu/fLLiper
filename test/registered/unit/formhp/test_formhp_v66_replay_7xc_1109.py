# SPDX-License-Identifier: Apache-2.0
"""Reviewer replay (review-surplus-1109, V66) on the 7xc head a9072f660: double count A.

7xb4 (aeb82714d) log: pass_start room 12346->4440 (-7906), experts 1488->9394; decode_break "zurueck 7906" measured against the LIVE room 12346
-> experts 9394->17300 (twice). Invariant: the mirror's room + experts is what was mapped/lent (13834) -- a give-back moves room to experts, it never creates MiB.
"""
from __future__ import annotations

import pytest

from flliper.srt import formhp_vram_haus as H

TOTAL, FLOOR = 32607.0, 400.0
INV = 4440.0 + 9394.0   # 13834 = 12346 + 1488


@pytest.fixture(autouse=True)
def _clean():
    H.reset_for_tests()
    H._LOG.keep_lines = 400
    H._LOG.lines.clear()
    yield
    H.reset_for_tests()


def _after_pass_start():
    h = H.arm(0, TOTAL, plan_line_mib=1024.0, hard_floor_mib=FLOOR)
    # 21:01:2x: the consumer holds 12346 MiB room, experts 1488; free includes the room's lent rows (pass_start docstring)
    h.measure(free_mib=1024.0 + 12346.0, owners={H.ROOM: 12346.0, H.EXPERTS: 1488.0}, slot_mib=126.6, room_ceiling_mib=0.0, move_mib=2.6, src={"frei": "replay"})
    h.state = H.IN_USE
    g = h.pass_start(H.Ask("chunk-room", 4440.0))
    s = h.snapshot
    return h, g, s


def _sum(h):
    o = h.snapshot.owners
    return float(o.get(H.ROOM, 0.0)) + float(o.get(H.EXPERTS, 0.0))


def test_v66_replay_pass_start_trims_and_conserves():
    h, g, s = _after_pass_start()
    assert s.owners[H.ROOM] == pytest.approx(4440.0, abs=127.0), (g.reason, s.owners)
    assert _sum(h) == pytest.approx(INV, abs=1e-3), s.owners


@pytest.mark.parametrize("decode_return", ["1", "0"])
def test_v66_replay_decode_break_against_the_live_room_counts_the_return_once(monkeypatch, decode_return):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_DECODE_RETURN", decode_return)
    h, _g, s = _after_pass_start()
    room_m = float(s.owners[H.ROOM])
    inv = room_m + float(s.owners[H.EXPERTS])
    seen = []
    # decode_break with the consumer's LIVE room (12346), twice (the give-back has not landed), then the round tick with a decode batch, then the landing
    for _ in range(2):
        h.decode_break(room_mib=12346.0, episode_open=True)
        seen.append(dict(h.snapshot.owners))
        assert _sum(h) <= inv + 1e-3, (decode_return, seen)
    h.tick(H.TickFacts(room_mib=12346.0, prefill_waits=True, chain_decoded=True, next_admitted=1, kv_blocked=False, decode_batch=True, event=7, why="replay"))
    seen.append(dict(h.snapshot.owners))
    assert _sum(h) <= inv + 1e-3, (decode_return, seen)
    h.pass_end(False, why="replay", room_mib=12346.0)
    seen.append(dict(h.snapshot.owners))
    assert _sum(h) <= inv + 1e-3, (decode_return, seen)
    h.room_landed(0.0)
    seen.append(dict(h.snapshot.owners))
    assert _sum(h) <= inv + 1e-3, (decode_return, seen)
    e = float(h.snapshot.owners[H.EXPERTS])
    assert e < 17300.0 - 1.0, (decode_return, seen)               # the 7xb4 figure (9394 + 7906) must not come back
    if decode_return == "1":
        assert e == pytest.approx(inv, abs=1e-3), seen            # F5: the whole MIRROR room (4440) went to the experts, once
        assert float(h.snapshot.owners.get(H.ROOM, 0.0)) == 0.0
