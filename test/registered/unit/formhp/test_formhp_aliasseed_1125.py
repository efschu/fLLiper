# SPDX-License-Identifier: Apache-2.0
"""formhp-aliasseed-1125 (234): the alias cut of a boot's FIRST wide pass counts with a measured outside price.

WIEDERKEHREND: Z1D22 and Z1D35 -- "VRAMLEDGER OOM rank=0 ... tried 20 MiB with 5 MiB free" in ``formhp_exchange._pack``
in the first 4032-row pass after the boot (a near miss in every boot of 25.11.: 7-325 MiB free at that pass's peak). The room of that pass
is nearly all held by the alias ("ROOM-ALIAS lend held_mib=5928.0"), the cut that leaves driver room for the pass's outside priced it 0."""

import inspect

import pytest

from flliper.srt import formhp_kv_elastic as KE

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(KE.ALIAS_OUTSIDE_SEED_ENV, raising=False)
    yield


def test_234_the_seed_is_the_rig_s_learned_price_per_row():
    assert KE.alias_outside_seed_bytes(4096, 0) == 986 * MIB
    assert KE.alias_outside_seed_bytes(4032, 0) == int(4032 * (986.0 / 4096.0) * MIB)
    assert KE.alias_outside_seed_bytes(64, 0) < 16 * MIB           # a 64-row pass of the warm-up is not taxed


def test_234_a_boot_that_measured_its_own_outside_takes_no_seed():
    assert KE.alias_outside_seed_bytes(4032, 1) == 0
    assert KE.alias_outside_seed_bytes(4032, 338 * MIB) == 0
    assert KE.alias_outside_seed_bytes(0, 0) == 0


def test_234_switch_off(monkeypatch):
    monkeypatch.setenv(KE.ALIAS_OUTSIDE_SEED_ENV, "0")
    assert KE.alias_outside_seed_bytes(4096, 0) == 0


def test_234_the_first_pass_of_z1d34_keeps_driver_room_for_its_outside():
    """Driver-free 851 MiB before the pass, the books of the moment 403 MiB (fill 84 + kv-ahead 63 + swap staging 256), floor
    400; the learned outside 0 (only the context buffer's 16 MiB class block) -> no cut, "CUDA free at the peak 51 MiB"."""
    drv = (851 - 403) * MIB
    floor = 400 * MIB
    assert KE.alias_outside_sub(16 * MIB, drv, floor) == 0                       # before: every byte of the lend held by the alias
    out = max(16 * MIB, KE.alias_outside_seed_bytes(4032, 0))
    cut = KE.alias_outside_sub(out, drv, floor)
    assert 900 * MIB < cut < 940 * MIB                                           # now: ~0.9 GiB of the lend stay plain unmaps = driver room


def test_234_the_cut_s_inputs_ask_the_seed_with_the_learned_price():
    src = inspect.getsource(KE._alias_outside_inputs)
    i = src.index("out = int(_pp.outside_price_bytes(int(rows)))")
    j = src.index("alias_outside_seed_bytes(int(rows), int(_pp._outside_price_learned(int(rows))))")
    assert i < j < src.index("free = int(torch.cuda.mem_get_info()[0])")


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-aliaslend-1125 (236): the cut comes off the bytes THIS grow unmaps
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_236_the_base_is_never_more_than_the_grow_unmaps(monkeypatch):
    monkeypatch.delenv(KE.ALIAS_LEND_BASE_ENV, raising=False)
    assert KE.alias_lend_base(6912 * MIB, 5902 * MIB) == 5902 * MIB
    assert KE.alias_lend_base(2138 * MIB, 768 * MIB) == 768 * MIB
    assert KE.alias_lend_base(5376 * MIB, 5376 * MIB) == 5376 * MIB        # a lend from no room: as before
    assert KE.alias_lend_base(6912 * MIB, None) == 6912 * MIB              # an arena that cannot say: as before
    monkeypatch.setenv(KE.ALIAS_LEND_BASE_ENV, "0")
    assert KE.alias_lend_base(6912 * MIB, 5902 * MIB) == 6912 * MIB


def test_236_the_first_request_of_z1d36_keeps_what_the_cut_says():
    """"ROOM-ALIAS budget 6912 -> 5575 MiB ... by 1336 MiB", the grow unmapped 5902, "lend held_mib=5542.0" -- 360 MiB plain."""
    cut = 1336 * MIB
    before = max(0, 6912 * MIB - cut)
    assert 5902 * MIB - min(before, 5902 * MIB) < 400 * MIB                 # before: the hold took nearly all the grow unmapped
    after = max(0, KE.alias_lend_base(6912 * MIB, 5902 * MIB) - cut)
    assert 5902 * MIB - after == cut                                        # now: the cut's bytes stay plain
    step2 = max(0, KE.alias_lend_base(2138 * MIB, 768 * MIB) - 1060 * MIB)  # "grant room 6912->7680 (+768)", "budget 2138 -> 1077"
    assert step2 == 0                                                       # the whole second step stays plain


class _Arena:
    def __init__(self, held=0, level_mib=126):
        self._held, self._lv = held, level_mib

    def alias_held_bytes(self):
        return self._held

    def mapped(self, k):
        return int(k) * self._lv * MIB


def test_236_the_budget_reads_the_grow_s_bytes_once(monkeypatch):
    import types

    monkeypatch.setenv(KE.ALIAS_OUTSIDE_SEED_ENV, "0")
    monkeypatch.setattr(KE, "alias_outside_sub_on", lambda: False)
    monkeypatch.setattr(KE, "_alias_outside_book", lambda mib: None)
    ex = types.SimpleNamespace(transient=6912 * MIB, arena=_Arena(), counters={})
    ex._alias_lend_now = KE.HostKvElastic._alias_lend_bytes(ex, 140 * 126 * MIB, 93)      # the arena stands at level 140, goes to 93
    assert ex._alias_lend_now == 47 * 126 * MIB
    assert KE.HostKvElastic._alias_budget_bytes(ex) == 47 * 126 * MIB                     # not the transient's 6912
    assert "_alias_lend_now" not in ex.__dict__                                           # one grow's figure, never a later one's
    assert KE.HostKvElastic._alias_budget_bytes(ex) == 6912 * MIB                         # a caller without it: the base of before


def test_236_the_grow_hands_its_bytes_to_the_budget():
    src = inspect.getsource(KE.HostKvElastic)
    i = src.index("self._alias_lend_now = self._alias_lend_bytes(a0, k_to)")
    j = src.index("self.arena.alias_budget = self._alias_budget_bytes()", i)
    assert 0 < j - i < 200
