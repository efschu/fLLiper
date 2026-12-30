# SPDX-License-Identifier: Apache-2.0
"""formhp-shadow-konto-1111 (T1.6): the shadow account per card AT THE HAUPTVERTEILER -- verwerfbar,
the recall = FREIGEBEN. ``Hauptverteiler`` keeps ``self._shadow`` (card -> (homes, MiB), absolute from the swap driver after every fill / flip /
discard through ``shadow_set``); ``konten`` shows the post so the planner sees it returns FIRST: a backed card (a V100 arena, real VRAM) gets the
own post ``schatten``, a Marlin card names it apart as ``schatten_in_spares_mib`` (its shadow homes sit in already booked spares -- no double
count), both carry ``verwerfbar_mib``. ``shadow_admit`` asks BEFORE a fill: backed -> ``arena_may_claim`` over homes x size, and since the post is
verwerfbar, ONE recall round comes before the refusal; Marlin homes are spares of an already booked arena -- granted by name. ``shadow_recall``
answers how many MiB become physically free; without a registered callback it is named and answers 0.0. The driver side: ``shadow_fill`` admits
per destination card (tier -> card through ``_card_of_tier``, backed through ``external_seats`` / ``seat_of_tier``), refuses by name
``shadow_refused_no_budget``, arms the recall callback and reports the host ShadowBook after every booking / flip / drop; the recall drops the
OLDEST shadows of the card's tiers -- Marlin answers its MiB at once (the home is spare again), the V100 copy is booked owed
(``_shadow_discard_owed``, ``shadow_discard_owed``) WITHOUT MiB until its peer discard really ran (open point T1.6b). CPU only.
"""

from __future__ import annotations

import os
import types

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_shadow as sh  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402

D = sc.CascadeSwapDriver
PEER = 1        # TIER_PEER1 -- card 1 (Marlin spare)
VT = 4          # tier of the first V100 seat -- card 3 (backed)


def setup_function(_f):
    vh.reset_for_tests()
    vh._LOG.keep_lines = 200


def _drv(**kw):
    d = object.__new__(D)
    d.disabled = None
    d.executor = types.SimpleNamespace()
    d.ticks = 0
    d.next_job = 7
    d.skips = {}
    d.job = None
    d.state = D.IDLE
    d.mailbox = types.SimpleNamespace(codec=types.SimpleNamespace(for_layer=lambda l: types.SimpleNamespace(nbytes=2 * 2 ** 20)))   # one home = 2 MiB
    d.external_seats = ()
    d.seat_of_tier = None
    for k, v in kw.items():
        setattr(d, k, v)
    return d


def _mv(l=0, e=7, d_t=PEER, d_a=11):
    return (l, e, PEER, 0, d_t, d_a)


# --------------------------------------------------------------------------------- the account + the konten post
def test_the_account_is_absolute_and_konten_names_backed_and_spare_apart():
    b = vh.BOSS
    vh.arm(1, 20480.0)                                             # an armed account joins the Hauptverteiler (the KONTO line rides it)
    b.shadow_set(1, 3, 6.0)
    assert b.shadow_mib(1) == 6.0
    b.shadow_set(1, 2, 4.0)                                        # absolute, not a drifting delta
    assert b.shadow_mib(1) == 4.0 and b.shadow_mib(9) == 0.0
    k = b.konten()[1]
    assert k["schatten_in_spares_mib"] == 4.0 and k["verwerfbar_mib"] == 4.0     # Marlin: named apart from "live", the homes are booked spares
    assert "schatten" not in k["posten"]
    vh._V100[3] = {}                                               # a backed card: its arena REALLY holds the copies
    b.shadow_set(3, 2, 8.0)
    k3 = b.konten()[3]
    assert k3["posten"]["schatten"] == 8.0 and k3["verwerfbar_mib"] == 8.0       # the V100 post is the card's own
    assert "schatten_in_spares_mib" not in k3


# --------------------------------------------------------------------------------- shadow_admit
def test_admit_grants_marlin_spares_by_name_and_asks_the_arena_for_backed_cards(monkeypatch):
    b = vh.BOSS
    ok, why = b.shadow_admit(1, 3, 2.0, False)
    assert ok is True and why == "spare home, no new VRAM" and b.counters["shadow_admit_ok"] == 1
    asks = []

    def arena(card, mib, **kw):
        asks.append((int(card), float(mib)))
        return True, ""

    monkeypatch.setattr(b, "arena_may_claim", arena)                # backed (V100): the REAL ask over homes x size
    ok, _why = b.shadow_admit(3, 4, 2.0, True)
    assert ok is True and asks == [(3, 8.0)] and b.counters["shadow_admit_ok"] == 2


def test_admit_refuses_by_name_after_one_recall_round(monkeypatch):
    b = vh.BOSS
    calls = []

    def arena(card, mib, **kw):   # (the real arena_may_claim also takes floor_mib / swap -- stage_book_peer calls it with them)
        calls.append(float(mib))
        return (False, "unter der Bodenlinie") if len(calls) == 1 else (True, "")

    def recall(n):                                                 # the card frees two of its homes (4 MiB real VRAM)
        return (2, 4.0)

    b.shadow_register_recall(3, recall)
    b.shadow_set(3, 2, 4.0)                                        # two homes of 2 MiB -- the recall can come up to TWO of them
    monkeypatch.setattr(b, "arena_may_claim", arena)
    ok, why = b.shadow_admit(3, 4, 2.0, True)                      # refuse -> recall (capped at the account: 2 homes) -> retry sees the freed MiB
    assert ok is True and calls == [8.0, 4.0] and why == ""        # need minus recalled: 8 - 4
    assert b.counters["shadow_recall"] == 1 and b.shadow_mib(3) == 0.0    # the account dropped by the answer
    assert any("ev=shadow_recall" in ln and "homes=2" in ln for ln in vh._LOG.lines)     # the recall round wrote its boss line
    monkeypatch.setattr(b, "arena_may_claim", lambda card, mib, **kw: (False, "unter der Bodenlinie"))
    ok2, why2 = b.shadow_admit(4, 2, 2.0, True)                    # WITHOUT a recall on this card: the refusal stands, named
    assert ok2 is False and why2 == "unter der Bodenlinie"
    assert b.counters["shadow_admit_refused"] == 1 and b.counters["shadow_recall_no_fn"] == 1
    assert any("entscheidung=kein Rueckruf registriert" in ln for ln in vh._LOG.lines)


# --------------------------------------------------------------------------------- shadow_recall
def test_recall_without_a_callback_is_named_and_answers_zero():
    b = vh.BOSS
    assert b.shadow_recall(1, 5.0, why="room") == 0.0
    assert b.counters["shadow_recall_no_fn"] == 1
    assert any("kein Rueckruf registriert" in ln for ln in vh._LOG.lines)


def test_recall_asks_only_what_it_needs_and_drops_the_account_by_the_answer():
    b = vh.BOSS
    got = []

    def fn(n):
        got.append(n)
        return (n, n * 2.0)                                        # two homes of 2 MiB

    b.shadow_set(1, 4, 8.0)                                        # per home 2 MiB
    b.shadow_register_recall(1, fn)
    freed = b.shadow_recall(1, 3.0, why="no_budget")               # ceil(3 / 2) = 2 homes -- capped at the account
    assert got == [2] and freed == 4.0
    assert b.shadow_mib(1) == 4.0 and b._shadow[1] == (2, 4.0)     # the account dropped by the ANSWER
    assert b.counters["shadow_recall"] == 1
    assert any("ev=shadow_recall" in ln and "entscheidung=heime zurueckgerufen" in ln for ln in vh._LOG.lines)


# --------------------------------------------------------------------------------- the driver side
def test_shadow_fill_refuses_no_budget_by_name_and_launches_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    monkeypatch.setattr(vh.BOSS, "shadow_admit", lambda card, homes, per, backed: (False, "budget zu knapp"))
    d = _drv()
    _st = sh.book_of(d.executor)
    _st.shadow.add(0, PEER, 11, 7)
    _st.shadow.mark_ready(0, PEER, 11)
    d._check_flip = lambda moves: None
    assert d.shadow_fill([_mv()]) is False
    assert d.skips == {"shadow_refused_no_budget": 1} and d.job is None


def test_the_fill_reports_the_homes_to_the_account_and_the_flip_commit_counts_them(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    d = _drv()
    seen = []
    d._launch = lambda job: seen.append(job)
    d._check_flip = lambda moves: None
    mv = [_mv(), _mv(e=8, d_a=12)]
    assert d.shadow_fill(mv) is True                               # real admit (Marlin spare: granted by name) + recall armed on card 1
    job = seen[0]
    D._fill_finish(d, job)                                         # the fill booked two READY shadows on tier 1 = card 1
    assert vh.BOSS.shadow_mib(1) == 4.0                            # homes x home-size, reported WITHOUT any patching
    assert callable(vh.BOSS._shadow_recall_fns.get(1))


def test_the_recall_drops_the_oldest_shadows_marlin_answers_mib_and_v100_owes_them(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    d = _drv()
    st = sh.book_of(d.executor)
    st.shadow.add(0, PEER, 11, 7, now=1.0)                         # the older copy
    st.shadow.add(0, PEER, 12, 8, now=2.0)
    st.shadow.mark_ready(0, PEER, 11)
    st.shadow.mark_ready(0, PEER, 12)
    assert D._shadow_recall_cb(d, 1, 1) == (1, 2.0)                # Marlin: the oldest home returns to the spares NOW -- MiB answered
    assert st.shadow.lookup(0, PEER, 8) == 12 and st.shadow.lookup(0, PEER, 7) is None
    assert d.skips == {} and getattr(d, "_shadow_discard_owed", None) in (None, [])
    d2 = _drv(external_seats={2})
    d2.seat_of_tier = {VT: 2}                                      # tier 4 = card 3: a V100 seat = backed
    st2 = sh.book_of(d2.executor)
    st2.shadow.add(0, VT, 9, 5, now=1.0)
    assert D._shadow_recall_cb(d2, 3, 1) == (1, 0.0)               # the peer discard has not ran: MiB NOT answered yet (open point T1.6b)
    assert d2._shadow_discard_owed == [(VT, 0, 5)] and d2.skips == {"shadow_discard_owed": 1}
    assert st2.shadow.lookup(0, VT, 5) is None                     # the HOST book dropped the entry either way


def test_recall_for_only_moves_when_the_account_holds():
    """D5: 'verwerfbar' for EVERY refusal of the card -- the small wrapper runs the recall only when the account holds MiB, silently otherwise."""
    b = vh.BOSS
    hits = []

    def fn(n):
        hits.append(n)
        return (1, 2.0)

    b.shadow_register_recall(1, fn)
    assert b.shadow_recall_for(1, 5.0, why="seat_book") == 0.0 and hits == []      # empty account: nothing sounds, nothing is called
    b.shadow_set(1, 2, 4.0)
    assert b.shadow_recall_for(1, 3.0, why="book_episode") == 2.0 and hits == [2]  # ceil(3/2) homes asked, the ANSWER (1 home, 2 MiB) drops the account
    assert b.shadow_mib(1) == 2.0

# --------------------------------------------------------------------------------- the source pins
def test_the_t16_spots_stand_in_the_sources():
    cas = open(sc.__file__, encoding="utf-8").read()
    assert cas.count("vh.BOSS.shadow_admit(c, n_h, per_home, c in backed_cards)") == 1
    assert cas.count("vh.BOSS.shadow_register_recall(c, lambda") == 1
    assert cas.count("CascadeSwapDriver._shadow_book_report(self)") == 3          # the fill finish, the shadow-flip commit, and homes a card has lent away
    assert cas.count("CascadeSwapDriver._shadow_book_report(drv)") == 2           # the drop after a real commit, and the one before a launch
    assert cas.count("CascadeSwapDriver._drop_launch_shadows(self, job)") == 1    # the launch-side safety drop runs for every plain job
    assert cas.count("return refuse(\"no_budget\")") == 1
    src = open(vh.__file__, encoding="utf-8").read()
    for fn in ("def shadow_set(", "def shadow_mib(", "def shadow_admit(", "def shadow_register_recall(", "def shadow_recall("):
        assert src.count(fn) == 1
    assert src.count("schatten_in_spares_mib") == 1                               # named apart for Marlin cards only
    assert src.count("def shadow_recall_for(") == 1
    assert src.count("self.shadow_recall_for(") == 2                               # seat_book WAIT + book_episode refusal (D5)
