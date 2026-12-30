# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (place 7): a give-back of the whole room that the arena refuses leaves an OWED rest, not a room in use (CPU only, plain pytest).

FINDING boots X3A29 / X3A30 / X3A32 (22.11.): at the end of the warm phases the household gives the last prefill's room back whole (FORMHP-VRAMHAUS
ev=pass_end "kein Prefill wartet: alles zurück"), the arena refuses ("the map-up to 214 rows was refused (alias busy: live pool blocks still sit on the
held cells): the rows stay owed") and the room kept standing as a room IN USE: ``kv_elastic.room_in_use`` True with no prefill anywhere. The decode's
heat exchange leaves the 5090 out while a prefill holds a room -- FORMHP-BUFSWAP xchg_nohost_room 2735 scans in the first two minutes after READY,
loads_host standing still, 19 % of a session's lookups on the 5090 (X3A30: 7 minutes, until a foreign long prompt happened to clear the room).
A partial give-back and the map thread's refusal already mark their rest owed (``room_owed``); the whole refusal did not.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_swapfast_1027 as sf  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MIB = 1 << 20
ALIAS = ("FORMHP-KVELASTIC: the map-up to 214 rows was refused (alias busy: live pool blocks still sit on the held cells): the rows stay owed, "
         "the next ask is priced on the real free bytes")


def _room(monkeypatch, refusal):
    card = sf._Card(free_mib=9000, general_cache_mib=0)                # the card could pay every row: only the arena says no
    ex = sf._elastic(card, transient_mib=2102)
    f = sf._fit(monkeypatch, card, ex)
    asked = []

    def set_transient(nbytes):
        asked.append(int(nbytes))
        raise ke.ElasticRefused(refusal)

    ex.set_transient = set_transient
    return f, ex, asked


def test_the_marker_is_the_tail_of_the_arenas_two_refusals():
    import inspect

    src = inspect.getsource(ke.HostKvElastic)
    assert src.count(cf.ROOM_OWED_REFUSAL) >= 2, "kv_elastic's 'alias busy' and 'driver-room floor' refusals both end on it"
    assert cf.ROOM_OWED_REFUSAL in ALIAS


def test_a_whole_give_back_refused_by_the_arena_is_owed_not_in_use(monkeypatch):
    f, ex, asked = _room(monkeypatch, ALIAS)
    assert ke.room_in_use(ex), "the last prefill's room, standing"
    f.room(16384, 0)                                                  # the pass is over, no prefill waits: everything back
    assert asked and asked[0] < 2102 * MIB, "a give-back was asked"
    assert ex.transient == 2102 * MIB, "nothing changed hands: the room stands"
    assert ex.room_owed is True and not ke.room_in_use(ex), "owed back -- the decode's exchange may use the 5090"
    assert f.owed_refused == 1


def test_a_refusal_that_keeps_the_room_for_a_predicted_grow_is_not_owed(monkeypatch):
    f, ex, asked = _room(monkeypatch, f"{ke.DEADBAND_MARK}: room kept 2102 MiB, a further grow is predicted (KV-AHEAD k=10 < 20: room)")
    f.room(16384, 0)
    assert asked and not getattr(ex, "room_owed", False) and ke.room_in_use(ex), "kept on purpose for a prefill that comes: the room's own hold, as before"
    assert not getattr(f, "owed_refused", 0)


def test_the_next_prefills_grow_makes_it_a_room_in_use_again(monkeypatch):
    """The owed mark ends where every owed mark ends: the next lend (test_formhp_swapfast2_1027::test_a_new_prefill_room_is_in_use_again)."""
    f, ex, asked = _room(monkeypatch, ALIAS)
    f.room(16384, 0)
    assert ex.room_owed is True
    del ex.set_transient                                               # the arena answers again
    monkeypatch.setattr(cf, "room_min_saved_chunks", lambda: 0)
    f.sample = (4096, 3000 * MIB)
    f._avail = 200 * MIB
    grown = []
    ex.grow = lambda tokens, *, sync_max=None, why=None, waiting=None, sync_ok=None: grown.append(tokens)
    monkeypatch.setattr(ke.HostKvElastic, "k_for", lambda self, t, g=None: self.k + 1)
    f._room_retry_t = 0.0
    f.room(1024, 60000)
    assert grown and not ex.room_owed and ke.room_in_use(ex)


# ---------------------------------------------------------------------------------------------------------------------------------
# place 7b: a give-back to nothing that pays no row now is owed, whatever cause named it

def test_a_household_give_back_to_nothing_that_pays_no_row_is_owed(monkeypatch):
    """FINDING boot X3A37 (22.11.): the Hauptverteiler decided "zurück 1534 MiB ... kein Prefill wartet: alles zurück" at every pass end
    (cause ``vramhaus-surplus``, want 0); the card paid no row (1163 MiB free); the standing room read as IN USE (FORMHP-ROOM-HANDBACK "still open ...
    transient=1534 MiB owed=False"), the 5090 stayed out of the exchange for the whole boot (xchg_nohost_room 16750, loads_host 3561)."""
    f = cf.ChunkFit(16384, 64)
    ex = type("Ex", (), {"k": 100, "room_owed": False})()
    f._room_wait(1534 * MIB, 2816, 2816, 0, 1163 * MIB, 1024 * MIB, 1024 * MIB, 0, 0, "vramhaus-surplus", ex, pass_only=False, want=0)
    assert ex.room_owed is False, "main-1224: an NVFP4 boot of the same ladder keeps its three causes, nobody has run it with this one"
    monkeypatch.setattr(cf, "_exl3_boot", lambda: True)
    f._room_wait(1534 * MIB, 2816, 2816, 0, 1163 * MIB, 1024 * MIB, 1024 * MIB, 0, 0, "vramhaus-surplus", ex, pass_only=False, want=0)
    assert ex.room_owed is True, "nobody wants the room: owed"
    ex.room_owed = False
    f._room_wait(1534 * MIB, 2816, 2816, 0, 1163 * MIB, 1024 * MIB, 1024 * MIB, 0, 0, "vramhaus-surplus", ex, pass_only=False, want=900 * MIB)
    assert ex.room_owed is False, "the Hauptverteiler keeps part of it for the episode's next pass: a room in use"
    for cause in ("prefill-done", "decode-protect", "saves-few"):
        ex.room_owed = False
        f._room_wait(1534 * MIB, 2816, 2816, 0, 1163 * MIB, 1024 * MIB, 1024 * MIB, 0, 0, cause, ex)
        assert ex.room_owed is True, cause                              # (the three causes of before, without a want)
    ex.room_owed = True
    f._room_wait(1534 * MIB, 2816, 2816, 4000, 1163 * MIB, 1024 * MIB, 1024 * MIB, 0, 0, "measured-surplus", ex, want=700 * MIB)
    assert ex.room_owed is False, "a prefill that still wants room: in use, as before"


def test_both_waits_of_the_room_decision_hand_the_want_on():
    import inspect

    src = inspect.getsource(cf.ChunkFit.room)
    assert src.count("self._room_wait(") == 2 and src.count("cause, ex, want=want, pass_only=") == 2
