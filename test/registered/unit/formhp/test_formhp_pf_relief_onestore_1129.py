# SPDX-License-Identifier: Apache-2.0
"""(368) formhp-pfrelief-onestore-1129: the prefill relief takes its records from the host's ONE Marlin form ring -- no relief ring of its own.

The prefill relief of the main line (formhp-pfrelief-1121, 9 commits) was missing in the PF2b line. Taken over as it was it opens a second pinned ring
("FORMHP-PFRELIEF ON ... relief ring (4503 MiB pinned = 1705 records, 1262 wanted now)" on the main line's boot of 24.11.) beside a host with 2-4.5 GiB
available. Counted on the running boot (Z1E13 29.11., pf2b-snap-977-ep8/9/11: the tier map against the ring's keys): the main ring (14735 records)
already holds 1855-1924 of the x4 seat's 2031-2103 residents (91 %).

Pinned (CPU, the harness of test_formhp_pf_relief_1121):
  * the partner cards compute the relieved experts from the MAIN ring (the row's slot words carry RING_MAIN), the sum is the dense reference, every lease
    goes back -- and the main ring gets no keep set and no plain prefetch of ours;
  * a record that is not in the main ring leaves its expert with the seat and is WANTED (qwen-uebertrag-1223 q5, ``FormStore.want``: read behind what the
    ring's other users announced; its own tests: test_formhp_qwen_relief_records_1223);
  * a card attaches with the table and the main ring alone (ring_bytes 0, no relief file), and refuses by name when the table names no ring at all;
  * the form of 21.11. (a ring of its own: keep set + reads) is unchanged behind the switch; the switch's default is ON;
  * the wiring in formhp_construct: the decision, ``ring_bytes=0``, the main ring as the store, no second FormStore.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import inspect

import pytest

import formhp_wp11_kit as kit
from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_placement as fp
from flliper.srt.layers.moe import formhp_pf_relief as pr

from test_formhp_pf_relief_1121 import CODE, COUNTS, X4, _arenas, _geo, _Lander, _run_round, _Store, _tier_fn, _tier_map4

MASK = (1 << pr.RING_SHIFT) - 1


def _one_store(tmap, main=None, wave=8, pslots=4, keep=0, cpu=False):
    """The host with the ONE store: ``main`` is the shared main ring; the table names no relief ring (ring_bytes 0)."""
    main = main if main is not None else _Store()
    table = pr.ReliefTable.create(None, kit.L, wave, stride=2, rec_bytes=2, ring_bytes=0, peer_slots_=pslots, main_bytes=int(main.ring.t.numel()))
    rl = pr.PfRelief(tmap, {X4: (CODE[X4], keep)}, main, lambda l: None, "cpu", wave=wave, min_chunks_=2, sub_chunk_rows=3, tier_fn=_tier_fn,
                     lander=_Lander(wave), host_tier=fp.TIER_HOST, cpu_tier=fp.TIER_CPU, table=table, owner_cards=[1, 2], layers_per_round=kit.L,
                     cpu_store=main if cpu else None, store_ring=pr.RING_MAIN, own_store=False)
    peers = {r: pr.PfReliefPeer(r, "cpu", lambda l: None, "", layers_per_round=kit.L, n_experts=kit.E, sub_chunk_rows=3, tier_fn=_tier_fn,
                                lander=_Lander(pslots), slots=pslots, attach=lambda _p: (table, None, main.ring.t)) for r in (1, 2)}
    for rp in peers.values():
        rp.paths = {"tab": "t", "ring": "r", "main": "m"}
    return rl, peers, table, main


@pytest.mark.parametrize("keep", [0, 1])
def test_the_partner_cards_compute_the_relieved_experts_from_the_one_main_ring(keep):
    tmap, geo = _tier_map4(), _geo()
    arenas = _arenas(tmap)
    rl, peers, table, main = _one_store(tmap, keep=keep)
    rl.refresh_ring(force=True)
    assert main.kept is None and main.asked == [], "the ONE store got a keep set / a background read from the relief: its LRU belongs to its other users"
    assert rl.stats["wanted"] == rl.stats["in_ring"] > 0
    assert all(rp.tick() for rp in peers.values()) and rl.ready_cards() == (1, 2)
    assert all(set(rp.rings) == {pr.RING_MAIN} and rp.ring is None for rp in peers.values())
    got, wins = _run_round(geo, tmap, arenas, rl, round_no=4, peers_rl=peers)       # (_run_round holds the sum against the dense reference)
    n_rel = COUNTS[CODE[X4]] - keep
    assert all(w is not None and w.staged.remote and set(w.wire) == {X4} for w in wins.values())
    assert rl.stats["remote_windows"] == kit.L and rl.stats["experts"] == n_rel * kit.L
    assert sum(rp.stats["experts"] for rp in peers.values()) == n_rel * kit.L
    row = table.read_row(kit.L - 1, rl._seq(4, kit.L - 1))
    assert row and all((s >> pr.RING_SHIFT) == pr.RING_MAIN and (s & MASK) == (kit.L - 1) * kit.E + e for e, _o, s in row), row
    assert main.busy == 0 and rl._leases == {}, "a leased record of the main ring did not go back at its window's close"
    assert main.kept is None and main.asked == []


def test_a_record_that_is_not_in_the_main_ring_leaves_its_expert_with_the_seat_and_is_wanted():
    tmap, geo = _tier_map4(), _geo()
    arenas = _arenas(tmap)
    tiers = tmap.host_tables()[0]
    x4 = {L: [int(e) for e in (tiers[L] == CODE[X4]).nonzero().flatten().tolist()] for L in range(kit.L)}
    gone = {(L, x4[L][0]) for L in range(kit.L)}                                    # one resident a layer has no record in the main ring
    have = {(L, e) for L in range(kit.L) for e in range(kit.E)} - gone
    rl, peers, table, main = _one_store(tmap, main=_Store(in_ring=have))
    rl.refresh_ring(force=True)
    assert rl.stats["wanted"] - rl.stats["in_ring"] == kit.L
    assert all(rp.tick() for rp in peers.values())
    got, wins = _run_round(geo, tmap, arenas, rl, round_no=4, peers_rl=peers)       # the sum still is the dense reference: the seat computed the missing ones
    assert rl.stats["experts"] == (COUNTS[CODE[X4]] - 1) * kit.L and rl.stats["missing"] >= kit.L
    for L in range(kit.L):
        row = table.read_row(L, rl._seq(4, L)) or []
        assert (L, x4[L][0]) not in {(L, e) for e, _o, _s in row}
    assert main.kept is None and main.asked == [], "a plain prefetch / keep set of ours would evict what PF2b keeps there"
    assert {k for ks in main.wanted for k in ks} == gone


def test_the_cpu_tier_experts_still_go_to_the_cards_from_the_same_ring():
    tmap, geo = _tier_map4(), _geo()
    arenas = _arenas(tmap)
    rl, peers, table, main = _one_store(tmap, cpu=True)
    assert rl.cpu_store is main and rl.store is main
    assert all(rp.tick() for rp in peers.values())
    _run_round(geo, tmap, arenas, rl, round_no=4, peers_rl=peers, cpu=True)
    assert rl.stats["cpu_experts"] > 0 and rl.stats["experts"] > 0
    assert main.busy == 0 and main.kept is None and main.asked == []


def test_a_card_attaches_with_the_table_and_the_main_ring_alone(tmp_path):
    """The production attach (files): no relief file exists, the table says ring_bytes 0 -- the card maps the main ring only."""
    from flliper.srt.layers.moe import formhp_bufswap_peer as bsp

    path = str(tmp_path / "mb")
    paths = pr.relief_paths(path)
    main = _Store()
    nb = int(main.ring.t.numel())
    with open(paths["main"], "wb") as f:
        f.write(bytes(nb))
    table = pr.ReliefTable.create(paths["tab"], kit.L, 8, stride=2, rec_bytes=2, ring_bytes=0, peer_slots_=4, main_bytes=nb)
    assert not os.path.exists(paths["ring"])
    rp = pr.PfReliefPeer(1, "cpu", lambda l: None, path, layers_per_round=kit.L, n_experts=kit.E, lander=_Lander(4), slots=4)
    try:
        assert rp.attach_at_boot(wait_s=1.0) is True and table.ready(1)
        assert set(rp.rings) == {pr.RING_MAIN} and rp._ring_block is None and rp._main_block is not None
    finally:
        bsp._RING_BLOCKS.pop(paths["main"], None)


def test_a_table_that_names_no_ring_at_all_is_refused_by_name(caplog):
    table = pr.ReliefTable.create(None, kit.L, 8, stride=2, rec_bytes=2, ring_bytes=0, peer_slots_=4, main_bytes=0)
    rp = pr.PfReliefPeer(1, "cpu", lambda l: None, "", layers_per_round=kit.L, n_experts=kit.E, lander=_Lander(4), slots=4, attach=lambda _p: (table, None))
    rp.paths = {"tab": "t", "ring": "r", "main": "m"}
    with caplog.at_level("WARNING"):
        assert rp.tick() is False and rp._failed and not table.ready(1)
    assert "neither a relief ring nor the host's main ring" in caplog.text


def test_a_ring_of_its_own_keeps_its_keep_set_and_reads_as_before():
    tmap = _tier_map4()
    store = _Store(in_ring=set())
    rl = pr.PfRelief(tmap, {X4: (CODE[X4], 0)}, store, lambda l: None, "cpu", wave=8, min_chunks_=2, sub_chunk_rows=3, tier_fn=_tier_fn, lander=_Lander(8),
                     host_tier=fp.TIER_HOST, cpu_tier=fp.TIER_CPU)
    assert rl.own_store is True and rl.store_ring == pr.RING_RELIEF
    assert rl.refresh_ring(force=True) == COUNTS[CODE[X4]] * kit.L
    assert store.kept and store.asked and len(store.asked[0]) == COUNTS[CODE[X4]] * kit.L


def test_the_switch_is_on_by_default():
    assert pr.one_store_on({}) is True and pr.one_store_on({pr.ENV_ONE_STORE: "1"}) is True
    for off in ("0", "off", "false", "no"):
        assert pr.one_store_on({pr.ENV_ONE_STORE: off}) is False


def test_the_wiring_in_formhp_construct():
    src = inspect.getsource(fc._attach_pf_relief)
    i_dec = src.index("one_store, one_why = False")
    i_main = src.index("store = main0")
    i_fs = src.index("store = FS.FormStore(")
    assert i_dec < i_main < i_fs, "the decision comes before any ring is opened"
    assert src.count("FS.FormStore(") == 1 and "driver.form_relief = store" in src[i_fs:]
    assert "ring_bytes=0 if one_store else int(store.n_slots) * int(store.stride)" in src
    assert "store_ring=PR.RING_MAIN if one_store else PR.RING_RELIEF, own_store=not one_store" in src
    assert "str(main0.ring_path) == paths[\"main\"]" in src and "PR.one_store_on()" in src
    assert "ONE STORE" in src and "a relief ring of its OWN is opened" in src
