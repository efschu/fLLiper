# SPDX-License-Identifier: Apache-2.0
"""formhp-seqscale2-1028. CPU only, plain pytest (never -n).

Live finding formb130 (boot_..._e4be11ce3f_1028_051139.D.log, seqscale 32df04d83 in): FORMHP-FILL-SRC-TORN 23x
on TP0, always the same 1-2 cells (handback ``restorable=2`` never restorable) after KV-AHEAD copy-downs
with stale=112/229 dropped=54/80 and a grow that demoted with ``standby=1639``.

Path: ``_standby_of`` counts a row as FREE when its standby claim names an expert NOT on the 5090 (a 3080 / CPU expert's
leftover claim). The copy-down wrote a victim's bytes into such a row (window open) and then did not adopt it (stale or a batch
dropped by a commit) -- the old claim stayed. The claimed expert came back to the 5090 (a cascade peer>host move), the claim
became its standby, a grow flipped it onto the row: ANOTHER expert's bytes at its home (the door computes with them; the fill
reads the odd row and refuses it forever). Before seqscale nothing even noticed.

Pinned here:
* the copy-down drops every claim on a row it writes (at the start) and on every row it wrote but did not adopt (red before:
  the grow flips the returning expert onto the victim's bytes);
* a row whose write window is open is no standby (grow ``has_bytes``, ``_standby_of``) and no zero-copy home (cascade);
* FORMHP-ROW-STUCK-ODD: a source row torn STUCK_ODD_N times at one unchanged odd sequence is named and counted -- never bent.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_kv_elastic_1026 as kt  # noqa: E402
import test_formhp_kvahead_1027 as AH  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

H, C, P1 = ke.TIER_HOST, ke.TIER_CPU, ke.TIER_PEER1


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setattr(ke, "ahead_on", lambda: True)
    monkeypatch.setattr(ke, "ahead_sync_max", lambda: 0)
    monkeypatch.setattr(ke, "ladder_wait_s", lambda: 3.0)
    monkeypatch.setattr(ke, "room_hold_s", lambda: 10.0)
    monkeypatch.delenv("FLLIPER_FORMHP_FILL_SRC_CHECK", raising=False)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


def _bring_to_host(w, l, e_in, e_out):
    """The cascade swaps 3080 expert ``e_in`` with 5090 expert ``e_out`` (a peer>host move)."""
    s_host = int(w.live.slot_of[l][e_out])
    s_peer = int(w.live.slot_of[l][e_in])
    t_peer = int(w.live.tier_of[l][e_in])
    w.store.put_host(l, s_host, e_in)
    cells = np.asarray([(l, e_in, H, s_host, -1), (l, e_out, t_peer, s_peer, -1)], np.int32)
    w.ex._apply_cells(cells)


def test_repro_a_dropped_copy_down_leaves_no_claim_a_grow_could_flip_onto():
    w = AH._world()
    ex = w.ex
    assert int(w.live.tier_of[0][6]) == P1
    ex.holder[0][3] = 6  # row 3 still carries the claim of 3080 expert 6 (its bytes once): FREE for the copy-down
    w.store.cpu[0][3].v = 6.0
    base = ex.store.read

    def read(tier, l, addr):  # the cascade commits while layer 0 is copied: that batch is dropped (bytes written)
        if l == 0:
            w.n_commits[0] += 1
        return base(tier, l, addr)

    ex.store.read = read
    ex.ahead_target(3)
    assert ex.ahead_pump() == "started"
    ex.ahead_pump(now=200.0)
    ex.store.read = base
    assert ex.counters["ahead_dropped"] == 3
    assert w.store.cpu[0][3].v != 6.0  # the copy-down overwrote it (a victim's bytes)
    assert 3 not in ex.holder[0], ex.holder[0]  # the claim went with the bytes (red before: 3 -> 6 stayed)
    _bring_to_host(w, 0, 6, 0)  # expert 6 back on the 5090 -- the old claim would be its standby now
    assert 6 not in AH._copies(ex, 0)
    ch = ex.grow(7000)  # 6 is the coldest host expert: a victim
    assert ch.demoted > 0
    kt._host_bytes_match(w)  # every CPU expert's row holds ITS bytes (red before: 6 flipped onto the victim's bytes)


def test_the_copy_down_drops_claims_at_its_start_and_counts_them():
    w = AH._world()
    ex = w.ex
    ex.holder[1][4] = 7
    ex.ahead_target(3)
    ex.ahead_pump()
    assert ex.counters.get("ahead_claim_dropped", 0) >= 1
    ex.ahead_pump(now=200.0)
    assert ex.holder[1].get(4) in (1, 3, 5)  # adopted: the victim's claim, never 7's


def test_an_open_window_is_no_standby_and_no_zero_copy_home():
    w = AH._world()
    ex = w.ex
    ex.holder[0][3] = 1  # host expert 1's standby copy
    tier_row, _slot_row, cpu_row_row = ex._rows(0)
    assert ex._standby_of(0, tier_row, cpu_row_row, need_free=False)[1] == {1: 3}
    assert ex._has_bytes(0)(3)
    w.store.open_rows = lambda l: frozenset({3}) if l == 0 else frozenset()  # a write into row 3 is open
    assert ex._standby_of(0, tier_row, cpu_row_row, need_free=False)[1] == {}
    assert not ex._has_bytes(0)(3) and ex._has_bytes(0)(4)
    # the cascade: a spare row with an open window is no zero-copy home
    rows = [types.SimpleNamespace(gu=torch.zeros(4, dtype=torch.uint8), down=torch.zeros(3, dtype=torch.uint8),
                                  sg=1.0, su=1.0, sd=1.0) for _ in range(3)]
    st = SC.HostSwapStore(types.SimpleNamespace(blocks={}), {0: rows})
    drv = types.SimpleNamespace(store=st)
    assert SC.CascadeSwapDriver._row_backed(drv, 0, 1)
    st.write_cpu_bytes(0, 1, types.SimpleNamespace(gu=torch.ones(4, dtype=torch.uint8), down=torch.ones(3, dtype=torch.uint8)))
    assert st.open_rows(0) == frozenset({1}) and not SC.CascadeSwapDriver._row_backed(drv, 0, 1)
    st.write_cpu_finish(0, 1, types.SimpleNamespace(sg=2.0, su=2.0, sd=3.0))
    assert st.open_rows(0) == frozenset() and SC.CascadeSwapDriver._row_backed(drv, 0, 1)


def test_stuck_odd_is_named_and_counted_never_bent(caplog):
    rows = [types.SimpleNamespace(gu=torch.zeros(4, dtype=torch.uint8), down=torch.zeros(3, dtype=torch.uint8),
                                  sg=1.0, su=1.0, sd=1.0) for _ in range(2)]
    st = SC.HostSwapStore(types.SimpleNamespace(blocks={}), {0: rows})
    st.write_cpu_bytes(0, 0, types.SimpleNamespace(gu=torch.ones(4, dtype=torch.uint8), down=torch.ones(3, dtype=torch.uint8)))
    s = st.row_seq(0, 0)
    assert s % 2 == 1
    with caplog.at_level("WARNING", logger=SC.logger.name):
        for i in range(SC.STUCK_ODD_N):
            assert ke._src_torn(st, [(0, 0), (0, 1)], [s, st.row_seq(0, 1)]).tolist() == [True, False]
    stuck = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-ROW-STUCK-ODD")]
    assert len(stuck) == 1 and "layer=0 row=0" in stuck[0] and f"torn_in_a_row={SC.STUCK_ODD_N}" in stuck[0]
    assert st.stuck_odd == 1 and st.row_seq(0, 0) == s  # named, not bent
    st.write_cpu_finish(0, 0, types.SimpleNamespace(sg=2.0, su=2.0, sd=3.0))  # the next complete write closes it
    s2 = st.row_seq(0, 0)
    assert s2 % 2 == 0 and not ke._src_torn(st, [(0, 0)], [s2]).any()
