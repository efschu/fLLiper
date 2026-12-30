# SPDX-License-Identifier: Apache-2.0
"""FORMHP-KV-REST, l2_room.keep (qwen-1228): what leaves the card while nobody asks goes into host RAM first where the disk alone has it.

Of two conversations that rest, the longer one keeps its place on the card, the other leaves at once. Its pages were often on the disk alone: a conversation that lies on the card is the first to give its places in host RAM
to others. So its next question read everything from the disk, a second for every 100 000 tokens, where the card had had it.

The server is that of test_l2_room_1226: the real tree, pool, arena, controller, store and its writer. The walk is the one of the idle server (formhp_kv_down._demote)."""
from __future__ import annotations

import os
import sys
import types
from collections import Counter

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_l2_room_1226 as L  # noqa: E402
from flliper.srt import formhp_kv_down as KD  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_kv_rest as KR  # noqa: E402
from flliper.srt.mem_cache import l2_room as lr  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_l2_room_1226 import KV, PAGE, PAGES, PASS, PLACES, _text, host  # noqa: E402,F401

register_cpu_ci(est_time=40, suite="base-a-test-cpu")
pytestmark = L.pytestmark
L3_ASYNC_REAL = True                                                                     # (the scheduler's forms of l3_secured, as there: conftest asks for it)


def tokens(n):
    return len(n.component_data[KV].value)


def on_card(h, rid):
    return [n is not None and n.component_data[KV].value is not None for n in h.nodes(rid)]


def leaves(h, *rids, to_ram=True, looks=200):
    """Everything of these conversations has to leave the card: slices of the idle walk, copies come through between them. -> (slices, what the walk did in all)"""
    above = {id(n): tokens(n) for rid in rids for n in h.nodes(rid) if n is not None and n.component_data[KV].value is not None}
    did, k = Counter(), 0
    while above and k < looks:
        k += 1
        r = KD._demote(h.tree, above, budget_ms=None, l3_direct=True, to_ram=to_ram)
        did.update(copied=len(r.into_ram), by_ram=r.demoted_l2, by_disk=r.demoted_l3, held=r.to_l2)
        if r.to_l2 and not r.into_ram and not r.region_freed_tokens:
            did["passages"] += 1
            h.tree.pdflip_idle_passage(0)
        h.land()
    assert not above, (did, [on_card(h, rid) for rid in rids])
    return k, did


def on_the_disk_alone(h, *rids):
    """They lie on the card, and gave their places in host RAM to others."""
    h.rests(40.0)
    for rid in rids:
        mine = {id(n) for n in h.nodes(rid)}
        lr.release(h.tree, h.pool, len(h.names[rid]), who=lambda r: id(r.node) in mine)
        assert h.places(rid) == [0] * len(h.nodes(rid)) and all(n.l3_present for n in h.nodes(rid)) and all(on_card(h, rid))


def test_it_is_copied_first_and_then_it_leaves(host):
    h, b = host(), _text(2, 6)
    h.talk("other", _text(1, 6)), h.talk("b", b)
    on_the_disk_alone(h, "b")
    h.copied.clear()
    files = {n: os.path.getmtime(h.file(n)) for n in h.names["b"]}
    k, did = leaves(h, "b")
    assert did["copied"] == did["by_ram"] == 6 and not did["by_disk"] and k <= 8, (k, did)   # (one more slice than nodes: a node leaves when its copy is there, and the next one is asked in the same slice)
    assert h.places("b") == [PAGES] * 6 and not any(on_card(h, "b")) and set(h.copied.values()) == {1}
    h.rests(20.0)
    assert {n: os.path.getmtime(h.file(n)) for n in h.names["b"]} == files, "the disk had it: it is not written once more"
    assert h.comes_back("b") == 6 * PAGES == h.on_the_disk("b", b)


def test_without_it_the_disk_alone_has_it(host):
    h = host()
    h.talk("b", _text(2, 6))
    on_the_disk_alone(h, "b")
    _k, did = leaves(h, "b", to_ram=False)
    assert did["by_disk"] == 6 and not did["copied"] and h.nodes("b") == [None] * 6
    assert h.comes_back("b") == 6 * PAGES


def test_who_has_rested_longer_makes_room_and_who_is_younger_does_not(host):
    """Host RAM is full of two others, both have left the card."""
    h = host()
    h.talk("old", _text(1, 5))
    h.talk("b", _text(2, 4))
    on_the_disk_alone(h, "b")
    h.talk("young", _text(3, 5))
    h.rests(40.0)
    for rid in ("old", "young"):
        L._off_the_card(h, rid)
    free = PLACES - sum(sum(h.places(r)) for r in ("old", "young"))
    assert free == 0 and sum(h.places("old")) == sum(h.places("young")) == 5 * PAGES
    _k, did = leaves(h, "b")
    assert did["by_ram"] == 4 and h.places("b") == [PAGES] * 4
    assert sum(h.places("young")) == 5 * PAGES and sum(h.places("old")) == PAGES, "the longest at rest gives as much as is needed, from its end on"
    assert h.comes_back("old") == h.comes_back("young") == 5 * PAGES


def test_the_younger_one_gives_nothing_and_what_finds_no_place_goes_to_the_disk(host):
    h = host()
    h.talk("old", _text(1, 3))
    h.talk("b", _text(2, 4))
    on_the_disk_alone(h, "b")
    h.talk("young", _text(3, 7))
    h.rests(40.0)
    for rid in ("old", "young"):
        L._off_the_card(h, rid)
    assert sum(h.places("old")) + sum(h.places("young")) == PLACES
    _k, did = leaves(h, "b")
    assert h.places("b") == [PAGES] * 3 + [0] and did["by_disk"] == 1 and sum(h.places("young")) == 7 * PAGES and h.places("old") == [0] * 3
    assert h.comes_back("b") == 4 * PAGES


def test_what_was_begun_is_not_taken_from_under_it(host):
    """The end of the one lies in host RAM already, the rest is on its way there; the other is younger and asks for more than is left."""
    h = host()
    h.talk("b", _text(2, 6)), h.talk("c", _text(3, 6))
    on_the_disk_alone(h, "b", "c")
    b, c = h.nodes("b"), h.nodes("c")
    line = {id(n): tokens(n) for n in (*b, *c)}
    for n in (b[5], b[4]):
        assert lr.keep(h.tree, b[: b.index(n) + 1][::-1], line)
        h.land()
        h.tree._evict_device_leaf(n, Counter()), line.pop(id(n))
    assert lr.keep(h.tree, c[::-1], line) is False and h.places("b") == [0] * 4 + [PAGES] * 2
    assert lr.keep(h.tree, c[3::-1], line) is True, "four of the other and the four that are begun: that fits"


def test_a_copy_of_what_stays_on_the_card_is_one_too_many(host):
    """The one conversation that keeps its place is younger here: it needs its places in host RAM the least."""
    h = host()
    h.talk("b", _text(2, 4))
    on_the_disk_alone(h, "b")
    h.talk("stays", _text(1, 10))
    h.rests(40.0)
    assert sum(h.places("stays")) == PLACES and all(on_card(h, "stays"))
    _k, did = leaves(h, "b")
    assert did["by_ram"] == 4 and h.places("b") == [PAGES] * 4 and all(on_card(h, "stays"))
    assert h.comes_back("stays") == 10 * PAGES


def test_two_that_leave_together_do_not_take_each_others_copies(host):
    """Six passes each, host RAM has room for ten: one goes there whole, of the other what still fits, from its first page on."""
    h = host()
    h.talk("b", _text(2, 6)), h.talk("c", _text(3, 6))
    on_the_disk_alone(h, "b", "c")
    h.copied.clear()
    _k, did = leaves(h, "b", "c")
    got = sorted((sum(h.places(r)) // PAGES for r in ("b", "c")), reverse=True)
    assert got == [6, 4] and set(h.copied.values()) == {1} and did["copied"] == 10 and did["by_disk"] == 2 and not did["passages"], (got, did)
    for r in ("b", "c"):
        assert h.comes_back(r) == 6 * PAGES
        kept = [n is not None for n in h.nodes(r)]
        assert kept == sorted(kept, reverse=True), "from the first page on"


def test_a_conversation_longer_than_host_ram_keeps_its_beginning_there(host):
    h = host()
    h.talk("b", _text(2, 14))
    on_the_disk_alone(h, "b")
    h.copied.clear()
    _k, did = leaves(h, "b")
    assert did["by_disk"] == 4 and did["by_ram"] == 10 and h.places("b") == [PAGES] * 10 + [0] * 4 and set(h.copied.values()) == {1}
    assert h.comes_back("b") == 14 * PAGES


def test_only_its_older_part_is_on_the_disk_alone(host):
    """The end was written a moment ago and lies in host RAM. Before, that copy was given back so that the part in front of it could leave."""
    h, b = host(), _text(2, 8)
    h.talk("b", b[: 5 * PASS])
    on_the_disk_alone(h, "b")
    h.ask("b", b), h.end("b")
    h.rests(20.0)
    assert h.places("b") == [0] * 5 + [PAGES] * 3
    _k, did = leaves(h, "b")
    assert h.places("b") == [PAGES] * 8 and not did["by_disk"] and not did["passages"]
    assert h.comes_back("b") == 8 * PAGES


def test_nothing_is_copied_that_only_host_ram_would_have(host, monkeypatch):
    """Without the rule for the places (FORMHP-L2-ROOM=0) it goes as before."""
    h = host()
    h.talk("b", _text(2, 6))
    on_the_disk_alone(h, "b")
    monkeypatch.setenv("FLLIPER_FORMHP_L2_ROOM", "0")
    assert lr.keep(h.tree, [h.nodes("b")[-1]], ()) is False


@pytest.fixture()
def idle(monkeypatch):
    """The idle server's own step (formhp_kv_elastic.lean_evict_step), a slice every 50 ms."""
    for name in [k for k in os.environ if k.startswith("FLLIPER_FORMHP_KV_LEAN")]:
        monkeypatch.delenv(name)
    monkeypatch.setattr(KR, "on", lambda: True)
    short = {"v": None}
    monkeypatch.setattr(KE, "_lean_host_short", lambda now: short["v"])
    monkeypatch.setattr(KE, "lean_idle_ms", lambda: 1e6)
    KE._LEAN_EVICT.update(target=None, idle_ep=None, idle_until=None, above=None, above_t=None, t_last=None, idle_t0=None, idle_stalls=None, follow=None)

    def rest(h, *, wants, host_short=False):
        """Nobody asks any more, the stage wants down to ``wants`` tokens. -> (slices until all above the line has left, the episode)"""
        monkeypatch.setattr(KE, "_lean_clock", lambda: h.now)
        ms = types.SimpleNamespace(pending=0, stage=1, stage_tokens=[wants, len(h.rows) - 1], air_tokens=0, formhp_rest=KR.Rest())
        ms.formhp_rest.tokens, ms.formhp_rest.short = wants, host_short
        sched = types.SimpleNamespace(_formhp_solo=True, tree_cache=h.tree, idle_sleeper=types.SimpleNamespace(_settled=True, work_seq=1), _formhp_mem_sched=ms)
        KE._lean_evict_offer(sched, ms, PAGE)
        line, k = KE._LEAN_EVICT["target"]["limit_slot"], 0
        while KD.above_nodes(h.tree, line) and k < 400:
            k += 1
            KE.lean_evict_step(sched, idle=True)
            h.land()
            h.now += 0.05
        assert k < 400, (KE._LEAN_EVICT["idle_ep"], [on_card(h, r) for r in h.names])
        return k, dict(KE._LEAN_EVICT["idle_ep"] or {})

    yield rest
    KE._lean_evict_clear()


def test_the_idle_step_takes_a_slice_or_two_a_node(host, idle):
    """A copy that is on its way is no reason to wait a second for the set above the line to be made anew."""
    h = host()
    h.talk("stays", _text(1, 8)), h.talk("b", _text(2, 6))
    on_the_disk_alone(h, "b")
    k, ep = idle(h, wants=8 * PASS)
    assert k <= 2 * 6 + 1 and ep["copied"] == 6 and h.places("b") == [PAGES] * 6 and all(on_card(h, "stays")), (k, ep)


def test_a_host_that_wants_its_ram_back_does_not_wait_for_copies(host, idle):
    h = host()
    h.talk("stays", _text(1, 8)), h.talk("b", _text(2, 6))
    on_the_disk_alone(h, "b")
    k, ep = idle(h, wants=8 * PASS, host_short=True)
    assert ep["copied"] == 0 and h.nodes("b") == [None] * 6 and h.comes_back("b") == 6 * PAGES, (k, ep)
