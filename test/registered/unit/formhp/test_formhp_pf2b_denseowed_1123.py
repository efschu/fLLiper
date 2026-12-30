# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-denseowed-1123 (74): the chunk room's give-back leaves the 5090's released dense weights their bytes. CPU only.

Z1B99 (376b31229e) 23.11.: "PF2B-DENSEFREE RELOAD FAILED ... set_spans rc=-12 ... 26 segment(s) could not be mapped back", 509 x Xid 13 MMU Fault on
the 5090, the server died. The room's hand-back had refilled the card ("card free 4129 MiB pays 9406 of 9984 MiB; keeps 768") two seconds before the
episode's dense reload; the item "pf2b_dense_owed" that DenseFree.posten() names was read by nobody."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_chunk_fit as CF

MIB = CF.MIB
MOD = "flliper.srt.formhp_pf2b_densefree"


@pytest.fixture
def dense(monkeypatch):
    df = types.SimpleNamespace(resident=True, owed_mib=0.0)
    monkeypatch.setitem(sys.modules, MOD, types.SimpleNamespace(get=lambda: df))
    CF._DENSE_OWED_SAID[0] = -1
    return df


def test_nothing_is_owed_outside_an_episode_and_without_pf2b(monkeypatch, dense):
    assert CF.pf2b_dense_owed_bytes() == 0                                   # resident
    monkeypatch.delitem(sys.modules, MOD)
    assert CF.pf2b_dense_owed_bytes() == 0                                   # PF2b never loaded: one dict read
    monkeypatch.setitem(sys.modules, MOD, types.SimpleNamespace(get=lambda: None))
    assert CF.pf2b_dense_owed_bytes() == 0
    monkeypatch.setitem(sys.modules, MOD, types.SimpleNamespace(get=lambda: (_ for _ in ()).throw(RuntimeError("x"))))
    assert CF.pf2b_dense_owed_bytes() == 0                                   # unreadable: nothing claimed, nothing raised


def test_released_weights_are_owed_and_named_once(dense, caplog):
    dense.resident, dense.owed_mib = False, 1794.0
    with caplog.at_level("INFO"):
        assert CF.pf2b_dense_owed_bytes() == 1794 * MIB
        assert CF.pf2b_dense_owed_bytes() == 1794 * MIB
    assert caplog.text.count("the give-back keeps +1794 MiB free for the PF2b episode's dense reload") == 1
    dense.resident, dense.owed_mib = True, 0.0                               # mapped back: owed nothing, the next episode is named again
    assert CF.pf2b_dense_owed_bytes() == 0 and CF._DENSE_OWED_SAID[0] == -1


def _fit(avail0):
    fit = CF.ChunkFit.__new__(CF.ChunkFit)
    fit._lend_avail0 = avail0
    return fit


def test_the_give_back_keeps_the_owed_bytes_on_top_of_every_bound(dense, monkeypatch):
    monkeypatch.setattr(CF.ChunkFit, "_floor_parts", staticmethod(lambda: (400, 0)))
    monkeypatch.setattr(CF, "_stage_commit", lambda *a, **k: None)
    monkeypatch.setattr(CF, "user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(CF, "lend_keep_oom_step_mib", lambda: 0)
    base_none = _fit(None).lend_keep_bytes(768 * MIB, 0)
    base_cap = _fit(600 * MIB).lend_keep_bytes(768 * MIB, 0)                 # the pre-lend state caps the plan keep ...
    base_floor = _fit(100 * MIB).lend_keep_bytes(768 * MIB, 0)               # ... and the floor bounds it from below
    assert (base_none, base_cap, base_floor) == (768 * MIB, 600 * MIB, 400 * MIB)
    dense.resident, dense.owed_mib = False, 1794.0                           # Z1B99: 1794 MiB of dense weights out
    assert _fit(None).lend_keep_bytes(768 * MIB, 0) == base_none + 1794 * MIB
    assert _fit(600 * MIB).lend_keep_bytes(768 * MIB, 0) == base_cap + 1794 * MIB     # not swallowed by the pre-lend cap: these bytes were OCCUPIED then
    assert _fit(100 * MIB).lend_keep_bytes(768 * MIB, 0) == base_floor + 1794 * MIB
    # the numbers of the crash: card free 4129 MiB, the room owed 9984 -- with the item booked the give-back pays 1794 MiB less and the reload has its bytes
    free, owed_room = 4129, 9984
    keep_before, keep_now = base_none // MIB, _fit(None).lend_keep_bytes(768 * MIB, 0) // MIB
    assert (free + owed_room - keep_before) - (free + owed_room - keep_now) == 1794


def test_the_item_densefree_names_is_the_one_read():
    from flliper.srt import formhp_pf2b_densefree as DF

    d = DF.DenseFree(ops=object())
    assert d.posten()["name"] == "pf2b_dense_owed" and d.resident and d.owed_mib == 0.0
    import inspect

    src = inspect.getsource(CF.pf2b_dense_owed_bytes)
    assert "owed_mib" in src and "resident" in src and "formhp_pf2b_densefree" in src


# ---------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-denseowed-surplus-1130 (410): the debt is booked in the Hauptverteiler's surplus measurement too
# ---------------------------------------------------------------------------------------------------------------------------------
def _driver(free_mib):
    return types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, mem_get_info=lambda: (int(free_mib) << 20, 32607 << 20)))


def test_410_a_surplus_event_does_not_see_the_owed_bytes_as_free(dense, monkeypatch):
    """Z1E37 (5af8a94fea) 30.11., one second after "DENSEFREE PHYS episode=5 unmapped=2530MiB ... the card has 3258 MiB free":
    "surplus_to_experts quelle=room_landed frei=2855 ... reserviert=0 ... k_cap=156->171 gemappt=1786 MiB"; at the episode's end
    "RELOAD FAILED ... released=1448MiB ... 31 segment(s) could not be mapped back", DenseReloadFailed ended the scheduler."""
    monkeypatch.setattr(CF, "prefill_startable_now", lambda: (False, True))
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_DENSE_OWED_SURPLUS", raising=False)
    m0 = CF.measure_event_avail(_driver(3258))
    assert m0["dense_owed_mib"] == 0.0 and "pf2b dense owed" not in m0["note"]
    dense.resident, dense.owed_mib = False, 2530.0
    m1 = CF.measure_event_avail(_driver(3258))
    assert m1["free_mib"] == m0["free_mib"] == 3258.0, "the driver's reading is not touched"
    assert m1["dense_owed_mib"] == 2530.0 and m1["books_mib"] - m0["books_mib"] == 2530.0
    assert m1["avail_mib"] <= max(0.0, m0["avail_mib"] - 2530.0) + 1e-6, "what a surplus event may hand out"
    assert m1["avail_mib"] < 1786.0, "the growth of 10:04:11Z (1786 MiB) no longer fits"
    assert "+ pf2b dense owed 2530)" in m1["note"]
    dense.resident, dense.owed_mib = True, 0.0                               # mapped back: the bytes are the household's again
    assert CF.measure_event_avail(_driver(3258))["avail_mib"] == m0["avail_mib"]


def test_410_the_switch_gives_the_measurement_of_before(dense, monkeypatch):
    monkeypatch.setattr(CF, "prefill_startable_now", lambda: (False, True))
    m0 = CF.measure_event_avail(_driver(3258))
    dense.resident, dense.owed_mib = False, 2530.0
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_DENSE_OWED_SURPLUS", "0")
    m1 = CF.measure_event_avail(_driver(3258))
    assert m1["avail_mib"] == m0["avail_mib"] and m1["dense_owed_mib"] == 0.0
