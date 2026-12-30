# SPDX-License-Identifier: Apache-2.0
"""arena3 (Image C, step 6): the CALLER side of the ring arming -- one function for V100 and 3080.

``formhp_arena_ackring.register_card_ring(card, rank, shm_dir)`` arms the host's ring reader of one card (PF2b numbering: the card IS the rank; both
arguments keep the mapping visible). Pinned here: the register runs WITH and WITHOUT a standing ring file (the reader opens it when it appears), the
evidence line names rank/card/path, the V100 join and the 3080 boot arming call the SAME function, and a real drain through roomoom's
``formhp_vram_arena_acct`` books the ring's acks in seq order -- with a named resync when a restarted writer brings a new epoch.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import inspect

import pytest

from flliper.srt import formhp_arena_ackring as AR  # noqa: E402
from flliper.srt import formhp_vram_arena_acct as AA  # noqa: E402


# -- (a)/(b) the shared caller function ------------------------------------------------------------------------------------------------------

def test_a_standing_ring_is_registered_and_named(tmp_path):
    calls, lines = [], []
    path = AR.ring_path(str(tmp_path), 3)
    w = AR.AckRingWriter(path, epoch=11, boot_ack={"ev": "boot", "committed_bytes": 0})
    assert AR.register_card_ring(3, 3, str(tmp_path), register=lambda c, p: calls.append((c, p)), log=lines.append) is True
    assert calls == [(3, path)] and lines and lines[0].startswith(f"FORMHP-ARENA-RING registered rank=3 card=3 path={path}")
    w.close()


def test_a_missing_ring_still_registers_and_names_none(tmp_path):
    calls, lines = [], []
    assert AR.register_card_ring(3, 9, str(tmp_path), register=lambda c, p: calls.append((c, p)), log=lines.append) is False
    assert calls == [(3, AR.ring_path(str(tmp_path), 9))], "the reader is armed anyway: it opens the file when the peer writes it"
    assert lines and lines[0].startswith("FORMHP-ARENA-RING none") and "ROWS records' acks stay the only transport" in lines[0]


# -- (c) the real read path: register -> ring -> drain -> account ----------------------------------------------------------------------------

class FakeBoss:
    """The Hauptverteiler surface ``book_ack_stream`` uses: ``arena_ack`` books into a fresh ArenaAccount, ``instrument_error`` is a no-op."""

    def __init__(self):
        self.acct = AA.ArenaAccount()
        self.calls = []

    def arena_ack(self, card, delta_bytes, committed_mib, seq, ev="land", layer=-1, slots=0, epoch=None, new_epoch=False, lost=0):
        r = self.acct.ack(card, delta_bytes, committed_mib, seq, ev, layer, slots, epoch=epoch, new_epoch=new_epoch, lost=lost)
        self.calls.append((int(seq), str(ev), self.acct.committed_mib(card)))
        return r                                   # book_ack_stream only counts acks whose arena_ack did not answer None

    def instrument_error(self, *a):
        pass


def test_the_drain_books_the_ring_in_seq_order_and_names_a_new_epoch(tmp_path):
    AA.reset_rings()
    boss = FakeBoss()
    assert AR.register_card_ring(3, 3, str(tmp_path)) is False          # default register; the file may come later
    w = AR.AckRingWriter(AR.ring_path(str(tmp_path), 3), epoch=11, boot_ack={"ev": "boot", "committed_bytes": 0})
    assert w.push({"ev": "land", "seq": 2, "layer": 1, "slots": 1, "delta_bytes": 2 << 20, "committed_bytes": 2 << 20})
    assert w.push({"ev": "release_many", "seq": 3, "layer": 1, "slots": 1, "delta_bytes": -(2 << 20), "committed_bytes": 0})
    assert AA.drain_arena_acks(boss, 3) == 3
    assert boss.calls == [(1, "boot", 0.0), (2, "land", 2.0), (3, "release_many", 0.0)], boss.calls     # seq order, the 2 MiB books and clears
    assert boss.acct.committed_mib(3) == 0.0
    w.close()
    w2 = AR.AckRingWriter(AR.ring_path(str(tmp_path), 3), epoch=22, boot_ack={"ev": "boot", "committed_bytes": 0})   # the restarted writer: same file, new epoch
    assert AA.drain_arena_acks(boss, 3) >= 1
    assert any("arena_resync" in ln and "epoch" in ln for ln in boss.acct.lines), list(boss.acct.lines)               # the restart is NAMED, never silent
    w2.close()


# -- (d) both callers use the SAME function --------------------------------------------------------------------------------------------------

def test_both_join_paths_call_the_same_register_function():
    from flliper.srt import formhp_peer_vram as PV
    from flliper.srt.layers.moe import formhp_v100_host as VH

    assert "register_card_ring(" in inspect.getsource(VH.register_v100_households)
    assert "register_card_ring(" in inspect.getsource(PV.arm_households_at_boot)


# -- (e) MUTANTE: "nur V100 registriert" -----------------------------------------------------------------------------------------------------

def test_mutant_only_the_v100_call_is_red_on_the_pin():
    from flliper.srt import formhp_peer_vram as PV

    src = inspect.getsource(PV.arm_households_at_boot)
    mutant = src.replace("register_card_ring(", "(lambda *a, **k: None)(")
    assert "register_card_ring(" not in mutant
    with pytest.raises(AssertionError):
        assert "register_card_ring(" in mutant       # the (d) pin on the mutant text: the 3080 boot would stop arming rings
