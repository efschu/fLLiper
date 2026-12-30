# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, what this card has for its part of a prompt that goes through all cards: the rows it has lent to experts count, and go back in front of it (``deepseek_v41_pd.Lead._room_here``, ``_rows_back``); how its places are shared out
between those that turn and those that hold experts that stay (``formhp_pd_plan.share``); and by how much such a prompt takes longer than its plan (``first_longer``).

The figures are start 91's: 102 499 tokens were reckoned beside 14 lent levels (4 006 MiB) in seven pieces of 14 645 tokens, 226 227 tokens took 24.1 s for 23.1 reckoned, and the 5090 stood 1.4 s for experts while its loader waited 16 s
for places. CPU only, plain pytest."""
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import test_deepseek_v41_lead_1228 as LT  # noqa: E402
import test_formhp_lend_rest_1224 as RT  # noqa: E402
import torch  # noqa: E402
from test_formhp_pd_card_1228 import books  # noqa: E402

from flliper.srt import formhp_lend_rows as LR  # noqa: E402
from flliper.srt import formhp_pd_plan as P  # noqa: E402
from flliper.srt import formhp_pd_room as R  # noqa: E402
from flliper.srt import formhp_pd_tools as TOOLS  # noqa: E402
from flliper.srt import formhp_pf2b_boot as boot  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_ledger as ledger  # noqa: E402
from flliper.srt.models import deepseek_v41_pd as PD  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

ggufs, staying, lent = LT.ggufs, LT.staying, RT.card
MIB = 1 << 20
LENT = 4006


# ---- the places of the ring ----------------------------------------------------------------------------------------------------------------------------
#: ms of a block's dense part in this card's order, experts of a block that stand here and that come, ms of one (computed; on its way): 32 319 tokens a piece
CARD = ([226.0] * 3 + [167.0] + [154.0] * 6, [44.5] * 10, [333.3] * 10, 85 / 377.8, 9400 / 22451)


def test_the_timeline_meets_the_card_that_stood_for_experts():
    ms, stood = P.line_ms(*CARD, 32, 128, 147, 7)
    assert abs(stood / 1378 - 1) < 0.15 and ms > stood
    n = 384 * len(CARD[0])
    alone, none = P.line_ms([10.0], [4.0], [0.0], 1.0, 9.0, 32, 64, 0, 3)
    assert (alone, none) == (42.0, 0.0) and n == 3840
    first, _s = P.line_ms([10.0], [0.0], [8.0], 1.0, 9.0, 8, 16, 8, 1)                        # (all of them stay: they are waited for once)
    both, _s = P.line_ms([10.0], [0.0], [8.0], 1.0, 9.0, 8, 16, 8, 2)
    assert first == 80.0 and both == first + 18.0


def test_the_places_are_shared_out_by_the_time_the_pieces_take():
    """MUTANT (128 turn, whatever the pieces are): 1.5 s more for the seven of start 91."""
    ring, stay = P.share(275, *CARD, 32, 7)
    assert ring + stay == 275 and ring % 32 == 0 and ring > 128
    ms = lambda r: P.line_ms(*CARD, 32, r, 275 - r, 7)[0]  # noqa: E731
    assert ms(ring) <= 1.01 * min(ms(r) for r in range(64, 257, 32)) and ms(128) - ms(ring) > 1000
    slow = (*CARD[:4], 1.25 * CARD[4])
    stood = lambda r: P.line_ms(*slow, 32, r, 275 - r, 7)[1]  # noqa: E731
    assert ring > 192 and stood(ring) < stood(192), "with a link a quarter slower the shortest ring that is enough today is not"
    for places in (64, 65, 96, 200, 400, 1000, 5000):
        ring, stay = P.share(places, *CARD, 32, 7)
        assert ring >= 64 and ring % 32 == 0 and ring + stay == places and stay >= 0
    narrow = ([d / 4 for d in CARD[0]], CARD[1], CARD[2], CARD[3] / 4, CARD[4])
    assert P.share(1000, *narrow, 32, 28)[1] >= P.share(1000, *CARD, 32, 7)[1], "the narrower the pieces, the more is saved by experts that stay"


def test_this_card_shares_its_places_out_with_what_it_has_been_seen_to_take(staying, monkeypatch):
    monkeypatch.setenv(TOOLS.ENV, "2")
    o = staying.order(0, 226227)
    seen, real = [], P.share
    monkeypatch.setattr(P, "share", lambda *a: seen.append(a) or real(*a))
    ring, stay = staying._share(o, 275, 32)
    places, dense, own, come, each, load, wave, k = seen[0]
    home = [b for s in o.plan.cut if s.rank == 0 for b in range(s.first, s.end)]
    assert (places, wave, k) == (275, 32, len(o.pieces)) and len(dense) == len(own) == len(come) == len(home) and all(a + b == 384 for a, b in zip(own, come))
    assert load == pytest.approx(6.912 / 16.5) and ring + stay == 275 and ring >= 128
    n = o.pieces[k // 2][1]
    total = sum(dense) + 384 * len(home) * each
    assert total == pytest.approx(sum(staying.rates[PD.STAYING].ms("5090", staying._model(stay=True).blocks[b], n, o.pieces[k // 2][0]) for b in home))
    assert staying._share(o, 100, 32) == (96, 4) and staying._share(o, 10 ** 6, 32)[1] <= 384 * len(home)
    monkeypatch.setattr(PD, "experts", lambda _real=PD.experts: _real()._replace(comes=0.0))
    assert staying._share(o, 275, 32) == (128, 147), "nobody has looked at how fast they come: as before"


# ---- the room ----------------------------------------------------------------------------------------------------------------------------------------------
class Lend:
    """``formhp_lend_rows.LendRows`` as far as it is asked: ``levels`` of 286 MiB."""

    level_bytes = 286 * MIB

    def __init__(self, levels):
        self.levels = levels

    def lent_levels(self):
        return self.levels


@pytest.fixture
def card(ggufs, monkeypatch, tmp_path):
    """A card whose lent rows stand in its books (the real ones, with the plan's post of a prompt pass) and are gone from the driver's free bytes."""
    from flliper.srt import formhp_kv_index_vmm as vmm

    m, lend = ggufs.m, Lend(14)
    led = books(ledger, tmp_path / "books.json")
    for name, mib, phase in (("experts, dense, drafter ...", 25500, "load"), (ledger.PASS_POST_NAME, 5953, "serve")):
        led.book(name, mib, phase)

    def lent(n):
        lend.levels = n
        led.hold(ledger.LEND_ROWS_SCOPE, 286.0 * n, lent=True, reserved=True)

    monkeypatch.setattr(m, "card", "a card"), monkeypatch.setattr(m, "_open", lambda: None), monkeypatch.setattr(m, "_stays_free", lambda: 656 * MIB), monkeypatch.setattr(m, "_pool_bytes", lambda: 0)
    monkeypatch.setattr(vmm, "owed_bytes", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _c=None: ((9205 - 286 * lend.levels) * MIB, 32607 * MIB))
    monkeypatch.setattr(ledger, "current", lambda: led)
    monkeypatch.setattr(LR, "returnable_bytes", lambda: lend.levels * lend.level_bytes)
    monkeypatch.setitem(LR._INSTALLED, "lend", lend)
    lent(14)
    yield types.SimpleNamespace(lead=ggufs, m=m, lend=lend, led=led, lent=lent)


@pytest.mark.parametrize("levels", [14, 28])
def test_rows_that_are_lent_are_room_for_a_prompt_through_all_cards(card, monkeypatch, levels):
    """MUTANT (their MiB are added to what the books leave beside them): with 28 levels, more than the plan's post of a pass, 854 MiB too much."""
    lead = card.lead
    card.lent(0)
    free = lead._room_here()
    assert lead._lent() == 0 and free == card.m._room() and 5953 * MIB <= free < 9205 * MIB
    card.lent(levels)
    scopes = dict(card.led.scopes)
    assert lead._lent() == levels and lead._room_here() == free, "the same as with nothing lent"
    assert card.m._room() < free and card.led.scopes == scopes, "this card's own pieces go by what is free, and the books stand as they were"
    monkeypatch.setattr(LR, "returnable_bytes", lambda: 0)   # (a switch nobody answers: they do not come back)
    assert lead._lent() == 0 and lead._room_here() == card.m._room()
    monkeypatch.setitem(LR._INSTALLED, "lend", None)
    assert lead._lent() == 0


def test_their_experts_are_not_this_cards_any_more(staying, monkeypatch):
    """A level is a row of every block, with an expert in it."""
    lead, tables = staying, PD.store_tables()
    was, now = lead._machine((), tables, False).held, lead._machine((), tables, False, 14).held
    assert all(now[k] == n - (0 if k[0] else 14) for k, n in was.items())
    assert min(lead._machine((), tables, False, 1000).held.values()) == 0


def test_beside_lent_rows_the_prompt_is_reckoned_in_pieces_as_wide_as_without(staying, monkeypatch):
    """MUTANT (the lent rows are taken for good): what start 91 did with 102 499 tokens."""
    keeps = lambda blocks, width, room: (lambda left: -1 if left < 64 else max(0, left - PD.STAY_RING))(int((room / MIB - 900 - 0.1 * width) // 6.6))       # noqa: E731
    monkeypatch.setattr(staying, "_keeps", keeps)
    monkeypatch.setenv(TOOLS.ENV, "2")
    got = {}
    for name, mib in (("lent rows taken", 6800 - LENT), ("lent rows back", 6800)):
        monkeypatch.setattr(staying, "_room_here", lambda mib=mib: mib * MIB)
        P._FIRST.clear()
        got[name] = staying.order(0, 102499).plan
    narrow, wide = got["lent rows taken"], got["lent rows back"]
    print({k: (round(v.seconds, 1), v.width) for k, v in got.items()})
    assert narrow.width < 17000 < 20000 < wide.width and narrow.seconds > wide.seconds + 1.0


def test_they_go_back_in_front_of_the_prompt_and_before_the_exchange_rests(staying, monkeypatch):
    """The exchange moves whoever stands in them. A prompt that goes another way takes back nothing here (the runtime's pass has asked for what it needs)."""
    said, drv, lend = [], types.SimpleNamespace(), Lend(14)
    monkeypatch.setattr(boot, "host_cascade", lambda: drv), monkeypatch.setattr(hooks, "_armed_exchange_driver", lambda: drv)
    monkeypatch.setattr(R, "host_rest", lambda _drv, _s: (said.append("rest"), ("", 0.0))[1])
    monkeypatch.setattr(LR, "before_prefill", lambda d, **k: said.append((d is drv, k["most"], k.get("need_mib"), callable(k["poll"]))))
    monkeypatch.setattr(LR, "returnable_bytes", lambda: lend.levels * lend.level_bytes), monkeypatch.setitem(LR._INSTALLED, "lend", lend)
    staying.comes(0, 226227, None, 16272)
    assert staying.next is not None and said == [(True, 0, None, True), "rest"]
    lend.levels = 0
    del said[:]
    staying.comes(0, 226227, None, 16272)
    assert said == ["rest"], "nothing is lent: nobody is asked"
    lend.levels = 14
    monkeypatch.setattr(staying, "order", lambda *a, **k: None)
    del said[:]
    staying.comes(0, 226227, None, 16272)
    assert said == [] and staying.next is None


def test_all_of_them_go_back_and_the_room_is_the_one_that_was_planned_with(lent, card, monkeypatch):
    """The real lend: a card with more free bytes than its books say leaves levels standing for any need the plan has. MUTANT (they are asked back by the plan's need): some stay, and the prompt has less room than it was planned with."""
    c = lent(post=200.0).begins(6.0)
    c.run(4.0)
    n = c.z.lent_levels()
    assert n > 8
    LR.before_prefill(c, poll=c.commit, need_mib=30.0)
    some = c.z.lent_levels()
    assert 0 < some < n
    LR.before_prefill(c, poll=c.commit, need_mib=30.0, most=3)
    assert c.z.lent_levels() == min(some, 3)
    LR.before_prefill(c, poll=c.commit, most=0)
    assert c.z.lent_levels() == 0
    monkeypatch.setitem(LR._INSTALLED, "lend", card.lend)
    planned = card.lead._room_here()
    monkeypatch.setattr(LR, "before_prefill", lambda _d, most=None, **_k: card.lent(min(card.lend.levels, most)))
    card.lead._rows_back()
    assert card.lend.levels == 0 and card.m._room() == planned == card.lead._room_here()


def test_the_way_back_is_in_the_time_of_the_prompt(staying, monkeypatch):
    plan = P.Plan(TOOLS.cut_of("0:3 3:3 1:2 0:1 4:3 2:2 0:6"), 32319, 23.1, {"asked": 2.0 * 32320, "stay": 1.0, "pieces": 7.0})
    monkeypatch.setattr(staying, "_staying", lambda *_a, **_k: plan)
    monkeypatch.setattr(staying, "_other", lambda *_a, **_k: 23.1 * 1.04 + staying._passed(226227) + PD.BACK_S / 2)
    assert staying.order(0, 226227) is not None
    monkeypatch.setattr(staying, "_lent", lambda: 14)
    assert staying.order(0, 226227) is None


# ---- how much longer it takes ----------------------------------------------------------------------------------------------------------------------------
def test_a_prompt_whose_experts_stay_has_a_factor_of_its_own(staying, monkeypatch):
    """24.1 s for 23.1 reckoned. MUTANT (by the number of its pieces, as those whose experts come with every piece): 1.1 of the plan, and the prompt of start 91 stayed with the partner cards for it."""
    assert PD.first_longer() == {True: 1.07, False: 1.1, PD.STAYING: 1.04} == staying.longer
    assert PD.longer_of(True, range(3)) == PD.longer_of(True, range(9)) == PD.STAYING and PD.longer_of(False, range(3)) is True and PD.longer_of(False, range(9)) is False
    other = 23.1 * 1.04 + staying._passed(226227) + 0.1        # (by however little: MUTANT, it has to save 5 % -- 26.2 s against 26.6 was not enough in start 91)
    plan = P.Plan(TOOLS.cut_of("0:3 3:3 1:2 0:1 4:3 2:2 0:6"), 32319, 23.1, {"asked": 2.0 * 32320, "stay": 1.0, "pieces": 7.0})
    monkeypatch.setattr(staying, "_staying", lambda *_a, **_k: plan), monkeypatch.setattr(staying, "_other", lambda *_a, **_k: other)
    assert staying.order(0, 226227) is not None
    monkeypatch.setattr(staying, "longer", {**staying.longer, PD.STAYING: 1.2})
    assert staying.order(0, 226227) is None


def test_what_such_a_prompt_took_is_no_word_about_the_others(staying, monkeypatch):
    monkeypatch.setenv(TOOLS.ENV, "2")
    o = staying.order(0, 226227)
    assert o.plan.parts["stay"] == 1.0
    monkeypatch.setattr(staying, "_walked", lambda *_a: 10.0)
    for _ in range(3):
        staying.learn(o, types.SimpleNamespace(ms={}), [], 12.0)
    assert staying.longer == {True: 1.07, False: 1.1, PD.STAYING: pytest.approx(1.2)}
