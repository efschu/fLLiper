# SPDX-License-Identifier: Apache-2.0
"""formhp-shadow-card-1111 (swap T1.3 + review D2): a card's LANDED-but-unpublished copy stays valid OVER jobs.
The marker rides the job word: ``shadow_fill`` gives its id as ``next_job | FILL_JOB_BIT`` and every book / header carries that word, so a
fill's copies are recognizable everywhere -- ``PeerSwapData`` keeps them in its shadow books (``_shadow`` / ``_shadow_at``), the COMMIT that
names the same home flips WITHOUT a copy, ``V100Peer._release_orphans`` never treats a fill's copy as an orphan, and
``OneCatArenaIO.discard`` gives a landed row back WITHOUT a table edit. Refused at the door stays only what is no peer tier at all (CPU /
host); V100 seats take shadows since T1.3. Review D2 splits the bookkeeping in two halves: ``_shadow_invalidate`` runs BEFORE the copies (a
foreign shadow on a home that is about to be overwritten ends there), ``_shadow_book`` runs AFTER the answered job (``end_job`` replied, no
refusal) -- a refused or rolled-back LAND leaves no phantom shadow. CPU only (importlib peer + SimpleNamespace stubs, like
test_formhp_v100_room_1106.py).

Pinned: (a) the fill id carries bit 29 while ``next_job`` stays plain, ``is_fill_job`` reads ONLY the bit, the LOW bits (record kind ``& 3``)
survive, and a smaller-than job comparison reads the REAL order behind the mask; (b) Marlin card: a fill LAND books ``(layer, expert) ->
home``, the COMMIT of a LATER job naming that home flips without copying bytes and empties the entry, the shadow survives two intervening
jobs (the ``commit()`` purge of ``_landed`` does not reach it), a copy of another expert into the same home invalidates the shadow (the next
COMMIT falls into the old copy path), ``discard`` removes without a table edit and calls the io hook (False from the hook keeps everything),
the booking half answers AFTER ``end_job`` (D2 order in the source AND on the books); (c) V100: ``_release_orphans`` leaves fill entries
standing and releases normal orphans, ``OneCatArenaIO.discard`` frees LANDED, never LIVE, never an empty slot, and the rollback of the NEXT
job frees nothing of an earlier one; (d) the changed spots stand in the sources exactly as often as they should.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

from flliper.srt.layers.moe import formhp_arena_1cat as AR  # noqa: E402
from flliper.srt.layers.moe import formhp_shadow as sh  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402

D = sc.CascadeSwapDriver
PEER = 1          # TIER_PEER1 -- a Marlin peer
V100 = 2          # TIER_PEER2 -- here: a seat that is EXTERNAL, allowed since T1.3
CPU = 3           # TIER_CPU -- no shadow on a non-peer tier


def _peer_mod():
    spec = importlib.util.spec_from_file_location("formhp_v100_peer_card", os.path.join(os.path.dirname(os.path.abspath(sc.__file__)), "formhp_v100_peer.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


P = _peer_mod()


def _drv(**kw):
    """Minimal plan-thread driver (same shape as the S5a file)."""
    d = object.__new__(D)
    d.disabled = None
    d.executor = types.SimpleNamespace()
    d.ticks = 0
    d.next_job = 7
    d.skips = {}
    d.job = None
    d.state = D.IDLE
    d.mailbox = None
    d.external_seats = ()
    return d


def _peer_data(io=None):
    """A REAL PeerSwapData over plain stubs (the constructor only assigns)."""
    mb = types.SimpleNamespace(index=lambda seat, direction, job: {(0, 8): 3, (1, 9): 1, (0, 7): 3}, bar=None, codec=None)
    tm = types.SimpleNamespace(tier_of=torch.zeros((2, 16), dtype=torch.int8), slot_of=torch.zeros((2, 16), dtype=torch.int16))
    return sc.PeerSwapData(mb, types.SimpleNamespace(blocks={}), PEER, 0, tm, arena_io=io if io is not None else types.SimpleNamespace())


def _seed_land(d, job, items):
    """The two halves of the bookkeeping in the production order of ``_land_copy_body`` (review D2): invalidate BEFORE the copies, book AFTER the answer."""
    d._shadow_invalidate(items)
    d._shadow_book(job, items)


# --------------------------------------------------------------------------------- (a) the marker in the job word
def test_the_fill_id_carries_the_bit_and_the_counter_stays_plain(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    assert sh.FILL_JOB_BIT == 1 << 29
    assert sh.is_fill_job(7 | sh.FILL_JOB_BIT) and not sh.is_fill_job(7)      # the bit answers alone -- small ids stay plain
    assert (7 | sh.FILL_JOB_BIT) & 3 == 7 & 3                                  # the LOW bits (record kind of ``last_job & 3``) survive the marker
    assert (7 | sh.FILL_JOB_BIT) & ~sh.FILL_JOB_BIT == 7                       # the mask reads the plain id back
    d = _drv()                                                                     # a plain Marlin peer destination fills
    seen = []
    d._launch = lambda job: seen.append(job)
    d._check_flip = lambda moves: None
    sh.book_of(d.executor).shadow.add(0, PEER, 11, 7)
    sh.book_of(d.executor).shadow.mark_ready(0, PEER, 11)
    assert d.shadow_fill([(0, 7, PEER, 0, PEER, 11)]) is True
    job = seen[0]
    assert job.id == (7 | sh.FILL_JOB_BIT) and d.next_job == 8                 # id flagged, counter plain
    d2 = _drv()                                                                  # review D4: a V100 seat is refused by name again
    d2.external_seats = {1}                                                      # tier 2 sits on external seat 1 here
    assert d2.shadow_fill([(0, 7, PEER, 0, V100, 5)]) is False
    assert d2.skips == {"shadow_refused_dest_v100_no_discard": 1}
    src = open(sc.__file__, encoding="utf-8").read()
    assert src.count("if (int(getattr(job, \"id\", 0) or 0) & ~_shadow.FILL_JOB_BIT) >= int(v[3])]") == 1   # the SRCQ leak read masks the bit


# --------------------------------------------------------------------------------- (b) the Marlin card books
def test_a_fill_lands_a_shadow_a_later_commit_flips_without_copying_and_the_entry_is_gone():
    d = _peer_data()
    fill = 7 | sh.FILL_JOB_BIT
    _seed_land(d, fill, [(3, 0, 7, 11)])                                       # what the LAND of the fill job books (D2 order)
    assert d.shadow_slots() == {(0, 7): 11}
    copies = []
    d._copy_in = lambda todo, btodo, job: (copies.append((list(todo), list(btodo))) or (0, None))
    d.commit(np.asarray([[0, 7, PEER, 11, -1]], np.int64), job=12)             # a LATER job's COMMIT names the same home
    assert copies == [([], [])]                                                # no bytes copied: the flip found the shadow
    assert d.stats.get("flipped", 0) == 1 and d.stats["landed"] == 0
    assert d.shadow_slots() == {} and d._shadow_at == {}                       # the home is live now -- the shadow book keeps no entry for it


def test_the_shadow_survives_two_intervening_jobs_while_plain_landed_entries_purge():
    d = _peer_data()
    fill = 7 | sh.FILL_JOB_BIT
    _seed_land(d, fill, [(3, 0, 7, 11)])
    d._landed[(fill, 0, 7)] = 11                                               # the fill's own _landed entry (job word flagged too)
    d._landed[(5, 1, 9)] = 4                                                   # a plain older job's LAND
    copies = []
    d._copy_in = lambda todo, btodo, job: copies.append((list(todo), list(btodo))) or (0, None)
    d.commit(np.asarray([[0, 8, PEER, 12, -1]], np.int64), job=8)              # intervening job one: copies (0, 8) into home 12
    d.commit(np.asarray([[1, 9, PEER, 13, -1]], np.int64), job=9)              # intervening job two (mailbox stub has no pair -> nothing to copy)
    assert d._landed.get((fill, 0, 7)) == 11                                   # the flagged entry stays above the purge
    assert (5, 1, 9) not in d._landed                                          # the plain one is purged as always
    assert d.shadow_slots() == {(0, 7): 11}                                    # the shadow outlived BOTH jobs


def test_a_foreign_copy_into_the_home_invalidates_the_shadow_and_the_next_commit_copies_again():
    d = _peer_data()
    fill = 7 | sh.FILL_JOB_BIT
    _seed_land(d, fill, [(3, 0, 7, 11)])
    _seed_land(d, 9, [(3, 0, 8, 11)])                                          # ANY landing: expert 8's bytes overwrite home 11
    assert d.shadow_slots() == {} and d._shadow_at == {(0, 11): 8}             # the stale shadow of expert 7 is gone with the old bytes
    copies = []
    d._copy_in = lambda todo, btodo, job: copies.append((list(todo), list(btodo))) or (0, None)
    d.commit(np.asarray([[0, 7, PEER, 11, -1]], np.int64), job=10)             # old path again: expert 7 comes over the mailbox
    assert copies == [([(3, 0, 7, 11)], [])]                                   # copied, not flipped (the mailbox stub names slot k=3)
    assert d.stats.get("flipped", 0) == 0


def test_a_refused_land_leaves_no_phantom_and_the_booking_follows_the_answer():
    """Review D2: the booking half runs AFTER ``_copy_in`` + ``end_job`` answered; the invalidating half BEFORE the bytes. A refused or
    rolled-back LAND ends inside the copy or in ``end_job`` -- both behind the booking call -- so it leaves no phantom shadow on the home."""
    d = _peer_data()
    d._shadow_invalidate([(3, 0, 7, 11)])                        # before the copies: the old shadow is gone ...
    assert d.shadow_slots() == {}
    d._shadow_book(7 | sh.FILL_JOB_BIT, [(3, 0, 7, 11)])         # ... after the answered job: now the shadow stands
    assert d.shadow_slots() == {(0, 7): 11}
    src = open(sc.__file__, encoding="utf-8").read()
    body = src[src.index("def _land_copy_body"):]
    body = body[:body.index("def _copy_in")]
    assert body.index("_shadow_invalidate(") < body.index("moved, dev = self._copy_in")     # invalidate ahead of the copies
    assert body.index("end(job)") < body.index("_shadow_book(")                             # booking behind the job's answer


def test_discard_removes_the_shadow_without_a_table_edit_and_a_refusing_hook_keeps_it():
    calls = []
    io = types.SimpleNamespace(discard=lambda l, e: calls.append((l, e)) or True)
    d = _peer_data(io=io)
    fill = 7 | sh.FILL_JOB_BIT
    _seed_land(d, fill, [(3, 0, 7, 11)])
    tier_before, slot_before = d.tier_map.tier_of.clone(), d.tier_map.slot_of.clone()
    assert d.discard(0, 7) is True
    assert calls == [(0, 7)] and d.shadow_slots() == {} and d._shadow_at == {}
    assert torch.equal(d.tier_map.tier_of, tier_before) and torch.equal(d.tier_map.slot_of, slot_before)   # Verwerfen ohne Tabellenwechsel
    io2 = types.SimpleNamespace(discard=lambda l, e: False)
    d2 = _peer_data(io=io2)
    _seed_land(d2, fill, [(3, 0, 7, 11)])
    assert d2.discard(0, 7) is False                                           # the hook says LIVE -- the entry stays for the next flip
    assert d2.shadow_slots() == {(0, 7): 11}
    d3 = _peer_data(io=types.SimpleNamespace())                                # Marlin block: no hook, the books ARE the state
    _seed_land(d3, fill, [(3, 0, 7, 11)])
    assert d3.discard(0, 7) is True and d3.shadow_slots() == {}


def test_a_lent_tail_drops_the_shadows_in_the_peer_book():
    """D3: a ROWS lend takes the rows >= kept of a layer into the pool -- the peer book drops the shadows on those homes at the lend itself."""
    d = _peer_data()
    _seed_land(d, 7 | sh.FILL_JOB_BIT, [(3, 0, 7, 11), (9, 0, 8, 5)])              # two shadows: home 11 and home 5 of layer 0
    assert d.shadow_slots() == {(0, 7): 11, (0, 8): 5}
    d._drop_tailed(0, 8, PEER)                                                     # the lend keeps 8 rows: homes >= 8 leave with the tail
    assert d.shadow_slots() == {(0, 8): 5} and d._shadow_at == {(0, 5): 8}         # home 11's shadow is gone, home 5's stays


def test_the_host_half_drops_the_tails_at_the_lend_send():
    monkey_home = __import__("os").environ
    monkey_home["FLLIPER_FORMHP_SHADOW"] = "1"
    try:
        d = _drv()
        st = sh.book_of(d.executor)
        st.shadow.add(0, PEER, 11, 7)
        st.shadow.mark_ready(0, PEER, 11)
        st.shadow.add(0, PEER, 5, 8)
        st.shadow.mark_ready(0, PEER, 5)
        d._drop_tail_shadows(PEER, {0: 8})                                         # the HOST half of D3, same event as the LEND send
        assert st.shadow.homes_of(0, PEER) == {5: 8}
    finally:
        monkey_home.pop("FLLIPER_FORMHP_SHADOW", None)


# --------------------------------------------------------------------------------- (c) the V100 side
class _Ing:
    """Minimal ingest stub: ``held[(L, e)] = (slot, live)``."""

    def __init__(self, held):
        self.held, self.released = dict(held), []

    def local_of(self, L, e):
        hit = self.held.get((int(L), int(e)))
        return None if hit is None else hit[0]

    def holds(self, L, live_only=False):
        return [e for (l, e), (_s, live) in self.held.items() if int(l) == int(L) and ((not live_only) or live)]

    def release(self, L, e, *, stream=None):
        self.released.append((int(L), int(e)))
        del self.held[(int(L), int(e))]
        return 0


def _orph_peer(landed_by, held):
    p = P.V100Peer.__new__(P.V100Peer)
    p.tier = 4
    p.pf_tiers = ()
    p.stream = types.SimpleNamespace()
    p.tier_of = np.zeros((4, 16), np.int8)
    p.ing = _Ing(held)
    p._landed_by = dict(landed_by)
    p.stats = {"swap": {"orphans": 0, "released": 0}}
    return p


def test_release_orphans_keeps_fill_copies_and_releases_normal_ones(monkeypatch):
    monkeypatch.setattr(torch.cuda, "stream", lambda s=None: contextlib.nullcontext())
    fill = 7 | sh.FILL_JOB_BIT
    p = _orph_peer({(3, 7): fill, (3, 8): 5}, {(3, 7): (2, False), (3, 8): (4, False)})
    assert p._release_orphans(9) == 1
    assert p._landed_by == {(3, 7): fill}                                      # the fill's landed copy is no orphan -- it stays over jobs
    assert p.ing.released == [(3, 8)]                                          # the plain orphan of the dropped job goes back
    assert p.stats["swap"]["orphans"] == 1 and p.stats["swap"]["released"] == 1
    assert p._release_orphans(0) == 0                                          # the KV-elastic record (job 0) still releases nothing
    assert p._landed_by == {(3, 7): fill} and len(p.ing.released) == 1


def test_arena_discard_frees_a_landed_copy_never_a_live_home():
    ing = _Ing({(3, 7): (2, False), (3, 8): (4, True)})                        # (3, 7) LANDED, (3, 8) LIVE
    io = AR.OneCatArenaIO(ing)
    assert io.discard(3, 7) is True and ing.released == [(3, 7)]               # the landed row goes back, the map was never touched
    assert io.discard(3, 8) is False and ing.released == [(3, 7)]              # LIVE home: never discarded
    assert io.discard(1, 9) is False and len(ing.released) == 1                # nothing held here


def test_the_rollback_of_the_next_job_frees_nothing_of_an_earlier_one():
    ing = _Ing({(3, 7): (2, False)})                                           # a fill's copy, committed by its own job meanwhile
    io = AR.OneCatArenaIO(ing)
    io.begin_job(8)                                                            # the NEXT job opens: its own book starts empty
    io.rollback(8)                                                             # a refusal of the next job rolls back THAT job only
    assert ing.released == [] and io.stats["rolled_back"] == 0
    assert ing.held[(3, 7)] == (2, False)                                      # the earlier job's landed copy is untouched


# --------------------------------------------------------------------------------- (d) the source pins
def test_the_changed_spots_stand_in_the_sources():
    cas = open(sc.__file__, encoding="utf-8").read()
    assert cas.count("job = _Job(self.next_job | _shadow.FILL_JOB_BIT,") == 1          # the fill job's flagged id
    assert cas.count("def _shadow_invalidate(self, items: Any) -> None:") == 1
    assert cas.count("def _shadow_book(self, job: int, items: Any) -> None:") == 1     # D2: the two halves of the bookkeeping
    assert cas.count("self._shadow_invalidate(") == 2                                  # BEFORE the copies: LAND body AND COMMIT path
    assert cas.count("self._shadow_book(") == 2                                        # AFTER the answered copy: same two places (review D2)
    assert cas.count("if self._shadow.get((int(layer), int(expert))) == int(slot):") == 1
    assert cas.count("def discard(self, layer: int, expert: int) -> bool:") == 1
    assert cas.count("def shadow_slots(self) -> Dict[Tuple[int, int], int]:") == 1
    assert cas.count("def _drop_tail_shadows(self, tier: int, kept_map: Mapping[int, int]) -> None:") == 1      # the host half of D3
    assert cas.count("self._drop_tail_shadows(int(tier), dict(e.get(\"kept\") or {}))") == 1                    # called right at the lend send
    pr = open(os.path.join(os.path.dirname(sc.__file__), "..", "..", "formhp_peer_rows.py"), encoding="utf-8").read()
    assert pr.count("def register_shadow_book(") == 1 and pr.count("drop_tailed_shadows(int(l), int(kept))") == 1
    shd = open(sh.__file__, encoding="utf-8").read()
    assert shd.count("FILL_JOB_BIT = 1 << 29") == 1 and shd.count("def is_fill_job(job) -> bool:") == 1
    peer = open(P.__file__, encoding="utf-8").read()
    assert peer.count("from flliper.srt.layers.moe.formhp_shadow import is_fill_job") == 1
    assert peer.count("if is_fill_job(j):") == 1                                       # the orphan release skips fill copies
    ar = open(AR.__file__, encoding="utf-8").read()
    assert ar.count("def discard(self, layer: int, expert: int) -> bool:") == 1        # the V100 arena's Verwerfen hook
