"""formhp-vramfill-1027: free 5090 VRAM goes back to expert slots (Waechter 27.10. "5090 hat 2271-3229 MiB frei
(> 2048 MiB) seit 10-15 s -- VRAM liegt brach statt Expertenplaetze zu halten", formb86 c0dc803df5).

1. the room's residue (formb86 / formb88 066efe0f43 "keep 88|90 MiB for a 0-row chunk ... pays no row back
   yet (waits 2 s)"): a transient inside one arena granule maps no row -- it must go back without a remap;
2. (formhp-leasecut-1109: part 3, the FORMHP-LEASE per-card ledger -- lend / give_back with a decode-aware linger, grow hysteresis,
   CardLender, install_card_lender -- is gone with formhp_card_lease.py; 7xa lent 0 times through it. The lender of record is the main
   distributor; test_formhp_leasecut_1109.py pins the removal.)
(The chunk room's own give-back -- formhp_chunk_fit -- is the planner's, 27.10.: not touched here.)
"""

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MIB = 1 << 20
LEVEL = int(48 * 2.6367 * MIB)  # one host slot per layer, all 48 layers


# ---------------------------------------------------------------------------------------------------------------------------
# 1. the residue inside one granule
# ---------------------------------------------------------------------------------------------------------------------------
class _Arena:
    slots_boot = 175

    def mapped(self, k):
        return int(k) * LEVEL

    def freed(self, k):
        return (self.slots_boot - int(k)) * LEVEL


class _Kv:
    def __init__(self, need):
        self._need = need

    def need(self, tokens, boot):
        return self._need


def _ex_with_residue(kv_need_mib=900, residue_mib=90):
    ex = ke.HostKvElastic.__new__(ke.HostKvElastic)
    ex.arena, ex.kv, ex.gdn = _Arena(), _Kv(kv_need_mib * MIB), None
    ex.tokens, ex.boot_tokens, ex._k_cache = 131072, 59776, {}
    ex.transient = residue_mib * MIB
    ex.k = ke.slots_for_stage(kv_need_mib * MIB + residue_mib * MIB, ex.arena.freed, ex.arena.slots_boot)
    ex.counters = {}
    # the give-back path runs through _room_hold, which reads what the real __init__ wires (formhp_kv_elastic.py:3910/3927):
    # the KV-AHEAD prediction (None = none) and the room-hold peak window (empty = no peak, the give-back is never held)
    ex._ahead, ex._room_win = None, ke.PeakWindow()
    calls = []
    ex.shrink = lambda tokens: calls.append(("shrink", tokens))
    ex.grow = lambda tokens: calls.append(("grow", tokens))
    return ex, calls


def test_repro_formb88_the_residue_maps_no_row():
    ex, _calls = _ex_with_residue()
    # the KV alone needs the same row count as KV + residue: the residue holds no row
    assert ke.slots_for_stage(900 * MIB, ex.arena.freed, ex.arena.slots_boot) == ex.k
    # "card free 865 MiB - near-OOM 400": 465 MiB of budget, and the give-back costs no byte
    assert ex.give_back_fit(0, 465 * MIB) == 0  # before: 90 MiB (held) -> "pays no row back yet" for the whole decode


def test_the_residue_goes_back_without_a_remap():
    ex, calls = _ex_with_residue()
    assert ex.set_transient(0) is None
    assert ex.transient == 0 and calls == []  # before: a shrink to the same rows (remap, fill scan, a KVELASTIC line)


def test_a_real_give_back_still_remaps_and_respects_the_budget():
    ex, calls = _ex_with_residue(kv_need_mib=900, residue_mib=1500)
    assert ex.give_back_fit(0, 100 * MIB) == ex.transient  # one level costs ~127 MiB: nothing fits 100 MiB
    got = ex.give_back_fit(0, 10_000 * MIB)
    assert got < ex.transient
    ex.set_transient(0)
    assert calls == [("shrink", 131072)]


# ---------------------------------------------------------------------------------------------------------------------------
# 2. the scheduler hook
# ---------------------------------------------------------------------------------------------------------------------------
def test_live_decode_reads_the_running_batch():
    from flliper.srt import formhp_scheduler_hooks as H

    class _B:
        def __init__(self, n):
            self.n = n

        def is_empty(self):
            return self.n == 0

    assert H.live_decode(types.SimpleNamespace(running_batch=_B(2))) is True
    assert H.live_decode(types.SimpleNamespace(running_batch=_B(0))) is False
    assert H.live_decode(types.SimpleNamespace()) is False
