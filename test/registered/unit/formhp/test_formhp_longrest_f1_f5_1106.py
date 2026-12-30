# SPDX-License-Identifier: Apache-2.0
"""§66 (item 7; replaces the old P1/P2): F1 the refusal names its real terms, F2 a ladder landing books like a full one, F3 prestage before the
floor path's refusal, F4/F5 the episode's ceiling is the level the CPU rows allowed (no refusal storm above it). F6 (the CPU-row leak under floors) is a ticket, not a fix."""

import inspect
import types

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_kv_elastic as KE

MIB = 1 << 20


def test_f1_the_terms_are_numbers_and_gdn_off_is_named_off():
    fake = types.SimpleNamespace(gdn=None, tokens=1048576, transient=11657 * MIB, k=45)
    txt = KE.HostKvElastic._unpayable_terms(fake, 1048576, 1048576)
    assert "kv 1048576->1048576 tokens" in txt and "gdn off" in txt and "lent room 11657 MiB" in txt and "slots/layer 45" in txt
    fake.gdn = types.SimpleNamespace(tokens=524288)
    assert "gdn 524288->2097152 tokens" in KE.HostKvElastic._unpayable_terms(fake, 1048576, 2097152)


def test_f1_the_message_no_longer_claims_gdn_bytes_when_gdn_is_off():
    src = inspect.getsource(KE.HostKvElastic._grow)
    assert '("" if self.gdn is None else " + GDN anchor")' in src and "_unpayable_terms(tokens_to, g_to)" in src


def test_f3_the_floor_path_prestages_before_its_refusal():
    src = inspect.getsource(KE.HostKvElastic._grow)
    i = src.index("once layer {l} keeps")
    before = src[:i]
    assert "n_pre = self.prestage(k_to)" in before[-900:], "the floor branch must write standby copies before it refuses"
    assert "prestaged {n_pre} standby row(s)" in src[i - 200:i + 900]


def test_f2_a_landing_books_lent_max_grows_topups_and_the_card_baseline(monkeypatch):
    f = cf.ChunkFit.__new__(cf.ChunkFit)
    f.room_topups, f._lend_avail0, f._avail = 0, None, 7 * MIB
    f._ph_small = []
    monkeypatch.setattr(cf, "_arena_regrow", lambda why: None)
    monkeypatch.setattr(cf, "_owed_alloc", lambda *a, **k: None)
    g0 = int(cf.LONGREST_STATS["grows"])
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP.update({"on": True, "lent_max": 2082 * MIB})
    f._lend_landed(p=True, topup=1, held=2082 * MIB, want=11657 * MIB, full_target=16384)
    assert cf.LONGREST_EP["lent_max"] == 11657 * MIB and int(cf.LONGREST_STATS["grows"]) == g0 + 1 and f.room_topups == 1
    assert f._lend_avail0 is None or f._lend_avail0 == 7 * MIB   # held > 0: the baseline of the first lend stays
    cf.LONGREST_EP.clear()


def test_f2_the_ladder_branch_calls_it_and_sets_the_episodes_ceiling():
    src = inspect.getsource(cf.ChunkFit.room)
    i = src.index("while step >= ROOM_MIN_STEP_MIB * MIB")
    ladder = src[i:i + 2600]
    assert "self._lend_landed(p=p, topup=topup, held=held, want=want, full_target=full_target)" in ladder
    assert 'LONGREST_EP["reached"] = int(want)' in ladder


def test_f4_f5_the_long_rest_cap_follows_the_reached_level():
    src = inspect.getsource(cf.ChunkFit.room)
    assert 'cap = min(cap, max(int(held), _reached))' in src and 'LONGREST_EP.get("reached", 0)' in src
    # the episode's dict is cleared at its begin: a new episode starts without a reached ceiling
    cf.LONGREST_EP.update({"reached": 5})
    cf._longrest_begin(0.0, 60000, 2048, 0, 2048, 9920, 3000 * MIB, 11966 * MIB)
    assert "reached" not in cf.LONGREST_EP
    cf.LONGREST_EP.clear()
