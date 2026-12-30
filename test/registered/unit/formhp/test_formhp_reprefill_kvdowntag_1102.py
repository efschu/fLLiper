# SPDX-License-Identifier: Apache-2.0
"""formhp-kvdowntag-1102: FORMHP-REPREFILL could not name "KV-DOWN took the node off the card" as a cause -- ``formhp_kv_down`` carries no rid.
KV-DOWN now hands the node's token chain to the instrument (``formhp_reprefill.note_kvdown``: last full-block chain value + block count + what
it did: l2 / l3drop / nocopy); a later prompt that holds that chain and computed it again beyond ``matched`` gets ``cause=kvdown_<kind>``.
Log only, bounded (4 tagged nodes a pass), default on (FLLIPER_FORMHP_REPREFILL)."""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import importlib.util
from pathlib import Path

import pytest

from flliper.srt import formhp_kv_down as kd
from flliper.srt import formhp_reprefill as rp


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_kdt_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KD = _sibling("test_formhp_kvdown_1028")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    rp._MEMO.clear()
    rp._SET.clear()
    rp._KVD.clear()
    rp._KVD_STAT.update(tagged=0, matched=0)
    rp._AGG.update(t0=None, reqs=0, computed=0, lost=0, lost_reqs=0, ms=0.0, by={})
    monkeypatch.delenv("FLLIPER_FORMHP_REPREFILL", raising=False)
    yield


def _prompt(seed, n):
    return [(seed * 7919 + i * 31) % 150000 for i in range(n)]


def _req(rid, ids, cached=0):
    return types.SimpleNamespace(rid=rid, origin_input_ids=list(ids), cached_tokens=cached, cached_tokens_device=0, cached_tokens_host=0,
                                 cached_tokens_storage=0, retracted_stain=False)


def test_a_reprefill_of_a_tagged_chain_names_the_kvdown_kind():
    base = _prompt(5, 9000)
    assert rp.note_kvdown(base[:8192], "l3drop", 8192)
    # the session's next turn: the same chain grown, the tree had lost its 8192 tokens -> computed again
    r = rp.note_prefill_end(_req("t2", base + _prompt(6, 1500), cached=0), log=lambda *a: None)
    assert r["lost"] > 0 and r["cause"] == "kvdown_l3drop"


def test_the_kinds_are_named_and_the_deeper_tag_wins():
    base = _prompt(7, 12000)
    rp.note_kvdown(base[:4096], "l2", 4096)
    rp.note_kvdown(base[:10240], "nocopy", 6144)
    r = rp.note_prefill_end(_req("t", base + _prompt(8, 600), cached=0), log=lambda *a: None)
    assert r["cause"] == "kvdown_nocopy"


def test_a_prefix_that_the_new_prompt_does_not_hold_is_not_blamed():
    rp.note_kvdown(_prompt(9, 8192), "l2", 8192)
    other = _prompt(10, 9000)
    rp.note_prefill_end(_req("x1", other, cached=0), log=lambda *a: None)
    r = rp.note_prefill_end(_req("x2", other + _prompt(11, 800), cached=0), log=lambda *a: None)
    assert r["cause"] != "kvdown_l2"  # the session memo names it instead


def test_tokens_matched_beyond_the_tag_are_not_a_reprefill_of_it():
    base = _prompt(12, 9000)
    rp.note_kvdown(base[:4096], "l2", 4096)
    rp.note_prefill_end(_req("a", base, cached=0), log=lambda *a: None)  # known to the session memo
    r = rp.note_prefill_end(_req("b", base + _prompt(13, 400), cached=8192), log=lambda *a: None)  # the tree still held 8192 >= the tag's reach
    assert r["cause"] != "kvdown_l2"


def test_the_specific_marks_win_over_the_kvdown_tag_and_the_tag_over_the_generic_ones():
    base = _prompt(14, 9000)
    rp.note_kvdown(base[:8192], "l2", 8192)
    r = rp.note_prefill_end(_req("t", base + _prompt(15, 500), cached=0), log=lambda *a: None)
    assert r["cause"] == "kvdown_l2"  # over tree_miss_known_session
    rq = _req("u", base + _prompt(16, 500), cached=0)
    rq._rp_anchor = ("read", "mamba", 0, False)
    assert rp.note_prefill_end(rq, log=lambda *a: None)["cause"].startswith("anchor_miss")


def test_a_state_refusal_is_named_as_such_not_as_the_old_kvdown_tag():
    """formhp-statecause-1129 (boot ..._dcabe1fb51_1129_130834, rid 099db58d): the match was refused for a missing recurrent state
    (``[#928 anchor] REFUSING resume``, the KV stood) and 50989 tokens were prefilled again; the line read ``cause=kvdown_l2`` because an old
    KV-DOWN tag of the chain matched. The refusal's mark names it; the mark is consumed (a later re-prefill of the request is its own)."""
    ids = _prompt(7, 6 * rp.BLOCK + 100)
    assert rp.note_kvdown(ids[: 5 * rp.BLOCK], "l2", 5 * rp.BLOCK)
    r = _req("state", ids, cached=0)
    r._rp_state = ("absent", 5 * rp.BLOCK)
    rec = rp.note_prefill_end(r, log=lambda *a: None)
    assert rec["lost"] == 5 * rp.BLOCK and rec["cause"] == "state_absent", rec
    assert r._rp_state is None
    # without the mark the old tag names it, as before
    r2 = _req("plain", ids, cached=0)
    assert rp.note_prefill_end(r2, log=lambda *a: None)["cause"] == "kvdown_l2"
    # a named anchor miss stays the more specific cause
    r3 = _req("both", ids, cached=0)
    r3._rp_state = ("absent", 5 * rp.BLOCK)
    r3._rp_anchor = ("match", "store_miss_unsecured", 5 * rp.BLOCK, 0)
    assert rp.note_prefill_end(r3, log=lambda *a: None)["cause"] == "anchor_miss:store_miss_unsecured"
    # nothing lost = no cause, whatever the mark says
    r4 = _req("hit", ids, cached=len(ids))
    r4._rp_state = ("absent", 0)
    assert rp.note_prefill_end(r4, log=lambda *a: None)["cause"] == "-"


def test_the_tag_store_is_bounded_and_unreadable_ids_are_nothing(monkeypatch):
    assert rp.note_kvdown(None, "l2") is False and rp.note_kvdown([1, 2, 3], "l2") is False  # shorter than a block
    base = _prompt(17, 1100)
    for i in range(rp.KVD_MAX + 20):
        rp.note_kvdown(base[:1024], "l2", i)
    assert len(rp._KVD) == rp.KVD_MAX


def test_switch_off_tags_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_REPREFILL", "0")
    assert rp.note_kvdown(_prompt(18, 2048), "l2") is False and not rp._KVD


# ---------------------------------------------------------------------------------------------------------------------------
# the KV-DOWN side: the chain is read before the eviction, the kind is what KV-DOWN did, the per-pass cap
# ---------------------------------------------------------------------------------------------------------------------------
class _Key:
    def __init__(self, ids):
        self.token_ids = ids

    def __len__(self):
        return len(self.token_ids)


def _keyed(tree, nid, ids, slots, parent=None, **kw):
    n = tree.add(nid, slots, parent=parent, **kw)
    n.key = _Key(list(ids))
    return n


def test_node_prefix_ids_walks_the_chain_from_the_root():
    t = KD._Tree(KD._Alloc())
    a = _keyed(t, "a", [1, 2, 3], [0, 1, 2])
    b = _keyed(t, "b", [4, 5], [3, 4], parent=a)
    assert kd.node_prefix_ids(b, t.root_node) == [1, 2, 3, 4, 5]
    c = t.add("c", [5], parent=b)  # a node with no key: unreadable
    assert kd.node_prefix_ids(c, t.root_node) is None


def test_demote_tags_an_l2_demotion_and_an_l3_drop_with_what_it_did(monkeypatch):
    t = KD._Tree(KD._Alloc())
    ids1 = _prompt(20, 1500)
    ids2 = _prompt(21, 1300)
    _keyed(t, "l2leaf", ids1, list(range(5000, 5000 + 1500)), l2=True)
    _keyed(t, "l3leaf", ids2, list(range(7000, 7000 + 1300)), l2=False, l3=True)
    res = kd.demote_above(t, limit_slot=4000)
    assert res.demoted_l2 == 1 and res.demoted_l3 == 1 and res.kvd_tagged == 2
    kinds = sorted(v[0] for v in rp._KVD.values())
    assert kinds == ["l2", "l3drop"]
    # and the later re-prefill of the dropped chain is named
    r = rp.note_prefill_end(_req("again", ids2 + _prompt(22, 700), cached=0), log=lambda *a: None)
    assert r["cause"] == "kvdown_l3drop"


def test_demote_tags_at_most_four_nodes_a_pass(monkeypatch):
    t = KD._Tree(KD._Alloc())
    for i in range(7):
        _keyed(t, f"n{i}", _prompt(30 + i, 1100), list(range(5000 + i * 1200, 5000 + i * 1200 + 1100)), l2=True)
    res = kd.demote_above(t, limit_slot=4000)
    assert res.demoted_l2 == 7 and res.kvd_tagged == kd.KVD_TAG_CAP == 4 and res.kvd_untagged == 3


def test_a_node_without_a_readable_chain_is_counted_not_tagged():
    t = KD._Tree(KD._Alloc())
    t.add("nokey", list(range(5000, 6100)), l2=True)  # the fake node has no key
    res = kd.demote_above(t, limit_slot=4000)
    assert res.demoted_l2 == 1 and res.kvd_tagged == 0 and res.kvd_untagged == 1


def test_switch_off_reads_no_chain(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_REPREFILL", "0")
    t = KD._Tree(KD._Alloc())
    _keyed(t, "a", _prompt(40, 1100), list(range(5000, 6100)), l2=True)
    res = kd.demote_above(t, limit_slot=4000)
    assert res.demoted_l2 == 1 and res.kvd_tagged == 0 and not rp._KVD  # behaviour identical, no tag


# ---------------------------------------------------------------------------------------------------------------------------
# review v2: K1 samples instead of the chain, K2 every chain read counts toward the cap
# ---------------------------------------------------------------------------------------------------------------------------
def _chain_nodes(tree, ids, cuts):
    """a parent chain whose segment boundaries are ``cuts`` (not multiples of the 64-token sample stride)"""
    parent, prev = None, 0
    nodes = []
    for i, c in enumerate(list(cuts) + [len(ids)]):
        n = tree.add(f"c{i}", [], parent=parent) if False else KD._Node(f"c{i}", None, parent or tree.root_node)
        n.key = _Key(list(ids[prev:c]))
        parent, prev = n, c
        nodes.append(n)
    return nodes


def test_k1_the_samples_make_the_same_block_chain_as_the_whole_chain():
    t = KD._Tree(KD._Alloc())
    ids = _prompt(50, 9731)
    for cuts in ([], [1], [63, 64, 65], [1000, 1001, 5000, 9000], [7, 77, 777, 7777]):
        nodes = _chain_nodes(KD._Tree(KD._Alloc()), ids, cuts)
        smp, total = kd.node_chain_samples(nodes[-1], nodes[0].parent, rp.SAMPLE)
        assert total == len(ids)
        assert rp.block_chain_sampled(smp, total) == rp.block_chain(ids), cuts
        assert len(smp) == -(-len(ids) // rp.SAMPLE)  # one token in 64: the chain is never built


def test_k1_a_tag_from_the_samples_is_the_tag_from_the_chain():
    ids = _prompt(51, 6000)
    nodes = _chain_nodes(KD._Tree(KD._Alloc()), ids, [500, 3333])
    smp, total = kd.node_chain_samples(nodes[-1], nodes[0].parent, rp.SAMPLE)
    assert rp.note_kvdown(None, "l2", 6000, samples=smp, total=total)
    a = list(rp._KVD.values())[-1]
    rp._KVD.clear()
    assert rp.note_kvdown(ids, "l2", 6000)
    assert a[:3] == list(rp._KVD.values())[-1][:3]


def test_k1_demote_reads_no_chain_list(monkeypatch):
    t = KD._Tree(KD._Alloc())
    _keyed(t, "a", _prompt(52, 1500), list(range(5000, 6500)), l2=True)
    monkeypatch.setattr(kd, "node_prefix_ids", lambda *a, **k: (_ for _ in ()).throw(AssertionError("the chain must not be built")))
    res = kd.demote_above(t, limit_slot=4000)
    assert res.kvd_tagged == 1


def test_k2_refused_nodes_and_short_chains_count_toward_the_cap(monkeypatch):
    calls = []
    real = kd.node_chain_samples
    monkeypatch.setattr(kd, "node_chain_samples", lambda *a, **k: calls.append(1) or real(*a, **k))
    t = KD._Tree(KD._Alloc())
    for i in range(10):  # store-backed childless leaves the tree's drop REFUSES
        _keyed(t, f"r{i}", _prompt(60 + i, 1200), list(range(5000 + i * 1300, 5000 + i * 1300 + 1200)), l2=False, l3=True)
    monkeypatch.setattr(t, "_pdflip_l3_drop", lambda n, tracker: False)
    res = kd.demote_above(t, limit_slot=4000)
    assert res.kept_refused == 10 and res.demoted_l3 == 0
    assert len(calls) <= kd.KVD_TAG_CAP and res.kvd_reads == len(calls) <= 4

    calls.clear()
    t2 = KD._Tree(KD._Alloc())
    for i in range(10):  # chains shorter than one block: demoted fine, no tag, still only 4 reads
        _keyed(t2, f"s{i}", _prompt(80 + i, 300), list(range(5000 + i * 400, 5000 + i * 400 + 300)), l2=True)
    res2 = kd.demote_above(t2, limit_slot=4000)
    assert res2.demoted_l2 == 10 and res2.kvd_tagged == 0 and len(calls) <= 4 and res2.kvd_reads <= 4
