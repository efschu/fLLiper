# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-STATE-ONLY): a prompt whose K/V stands in the tree reads its one missing state from the disk, not every page.

Start 15d (66d275a49b), 24.12.2026: a question behind a text of 172 000 tokens, all of them in the tree (card and host RAM). The state's read runs beside the scheduler, the match of that moment said "no state, nothing matched", and the store read
registered in the same breath took the whole prompt: 2 182 MB in 5.9 s for one state of 115 MB (6.57 s to the first token instead of 0.4).

The REAL flow of the state's read on its real thread (the harness of test_anchor_async_read_linec_1112: the real UnifiedRadixCache over stub nodes, a store whose reads block on a gate) under the REAL ``Scheduler._prefetch_kvcache``
and ``_drain_prefetch_progress``; recorded is what the store is asked for the K/V. MUTANT = the switch at 0: the whole prompt is asked for while the state is on its way."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import types

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt.environ import envs
from flliper.srt.managers import scheduler as sch
from flliper.srt.mem_cache import anchor_async_read as aar
from flliper.srt.mem_cache import match_refusal_census as census
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

import test_anchor_l3_resume_1101 as R
from test_anchor_async_read_linec_1112 import _wait_done, _world

PAGE, N = R.PAGE, 5
IDS = R.TOKENS + list(range(10_000, 10_000 + 2 * PAGE + 7))                                # the text of five pages, then the new question


class Sched:
    _prefetch_kvcache = sch.Scheduler._prefetch_kvcache
    _drain_prefetch_progress = sch.Scheduler._drain_prefetch_progress
    _note_prefetch_unregistered = sch.Scheduler._note_prefetch_unregistered

    def __init__(self, tree):
        self.enable_hicache_storage, self.page_size, self.tree_cache, self.waiting_queue, self.deferrals = True, PAGE, tree, [], []

    def _apply_prefetch_deferral(self, req, verdict, site):
        self.deferrals.append((req.rid, verdict, site))


class Req(types.SimpleNamespace):
    """The request's own match over the stub nodes: how deep the K/V goes, how deep a state lies."""

    def init_next_round_input(self, tree, cow_mamba=False):
        node, cum, kv, best, at = tree.root_node, 0, 0, 0, tree.root_node
        while node.children:
            node = next(iter(node.children.values()))
            if list(self.full_untruncated_fill_ids[cum:cum + len(node.key)]) != list(node.key.token_ids):
                break
            cum += len(node.key)
            kv = cum
            cd = node.component_data[ComponentType.MAMBA]
            if cd.value is not None or (cd.host_value is not None and cd.host_value.numel() > 0):
                best, at = cum, node
        self.matches += 1
        self.key_match_depth, self.state_anchor_depth, self.prefix_indices, self.host_hit_length, self.last_host_node = kv, best, [], best, at

    def _compute_max_prefix_len(self, n):
        return n - 1


@pytest.fixture
def rig(monkeypatch):
    stores = []

    def build(held, limit=PAGE, pages=5):
        store, t, nodes = _world(monkeypatch, held=held)
        stores.append(store)
        monkeypatch.setattr(sch, "STATE_ONLY_MIN_TOKENS", limit)
        monkeypatch.setattr(sch, "_STATE_ONLY_N", [0, 0])
        monkeypatch.setattr(census, "PREFETCH_GATE_COUNTS", {})
        for n in nodes + [t.root_node]:
            n.backuped, n.get_prefix_hash_values = True, lambda parent: []
        t.root_node.get_last_hash_value = lambda: None
        asked = []
        t.prefetch_from_storage = lambda rid, node, tokens, last_hash=None, prefix_keys=None, **kw: asked.append((rid, IDS.index(tokens[0]) if tokens else None, len(tokens)))
        t.prefetch_participation_is_collective, t.hicache_storage_pass_prefix_keys, t.drain_retired_prefetch = lambda: False, False, lambda: None
        t.cache_controller.store_presence_pages = lambda *a, **k: pages
        s = Sched(t)
        return types.SimpleNamespace(store=store, tree=t, nodes=nodes, s=s, asked=asked)

    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        yield build
    for x in stores:
        x.gate.set()                                                                        # (the one read thread of the process must not stay behind a closed gate)


def ask(r, rid="behind-the-text", ids=None, **kw):
    req = Req(rid=rid, full_untruncated_fill_ids=list(ids or IDS), extra_key=None, matches=0, key_match_depth=0, state_anchor_depth=0)
    verdict = r.s._prefetch_kvcache(req, **kw)
    r.s.waiting_queue.append(req)
    return req, verdict


def one_pass(r, req):
    """-> True while the drain holds the request."""
    return r.s._drain_prefetch_progress()[req.rid] is False


def pages_until_free(r, req):
    r.store.gate.set()
    for _ in range(8):
        _wait_done(req)
        if not one_pass(r, req):
            return
    raise AssertionError("held for ever")


def books():
    c = census.PREFETCH_GATE_COUNTS
    return c.get("intake", 0), sum(c.get(k, 0) for k in census.PREFETCH_INTAKE_PARTITION)


def test_while_the_state_is_on_its_way_nobody_asks_for_the_text(rig):
    r = rig(held={"p4"})                                                                   # the state of the text's end lies on the disk, its K/V in the tree
    req, verdict = ask(r)
    assert verdict == "declined:state_read_open" and r.asked == []
    assert one_pass(r, req) and one_pass(r, req) and r.asked == []                          # held by the state's read alone
    pages_until_free(r, req)
    assert r.nodes[4].component_data[ComponentType.MAMBA].host_value is not None             # it came, one blob
    assert len(r.store.threads) == 1 and set(r.store.threads) == {"anchor-async-read"}
    (_rid, start, n), = r.asked                                                              # asked once behind it: for what the tree does not hold
    assert start == N * PAGE and n == len(IDS) - 1 - N * PAGE
    assert r.s.deferrals == [(req.rid, r.s.deferrals[0][1], "state_read")] and req._969c_verdict == r.s.deferrals[0][1]
    assert books()[0] == books()[1] == 2


def test_the_room_reckons_with_the_text_that_is_there_while_its_state_is_on_the_way(rig, monkeypatch):
    r = rig(held={"p4"})
    monkeypatch.setitem(cf._TREE_CACHE, "tc", r.tree)
    r.tree.prefetch_loaded_tokens_by_reqid = {}
    req, _ = ask(r)
    req.origin_input_ids = list(IDS)
    assert cf.uncached_rows(req) == len(IDS) - N * PAGE                                      # not the whole prompt: nobody lends a room for it
    pages_until_free(r, req)
    assert cf.uncached_rows(req) == len(IDS) - N * PAGE
    r = rig(held=())
    monkeypatch.setitem(cf._TREE_CACHE, "tc", r.tree)
    r.tree.prefetch_loaded_tokens_by_reqid = {}
    req, _ = ask(r)
    req.origin_input_ids = list(IDS)
    pages_until_free(r, req)
    assert cf.uncached_rows(req) == len(IDS)                                                # no state came: everything has to be read


def test_a_shallower_state_is_waited_for_as_well_and_the_store_is_asked_from_there(rig):
    r = rig(held={"p2"})                                                                   # nothing at the end; the third page's end is secured (_world marks 3 and 4)
    req, _ = ask(r)
    r.store.gate.set()
    _wait_done(req)
    assert one_pass(r, req) and r.asked == []                                              # the end came back empty, the next one is being read: still nobody asks for the text
    pages_until_free(r, req)
    assert [a[1] for a in r.asked] == [3 * PAGE]


def test_where_no_state_comes_the_store_is_asked_as_before(rig):
    r = rig(held=())
    req, verdict = ask(r)
    assert verdict == "declined:state_read_open" and r.asked == []
    pages_until_free(r, req)
    assert [(a[1], a[2]) for a in r.asked] == [(0, len(IDS) - 1)] and req._prefetch_owed is False
    n = len(r.asked)
    assert not one_pass(r, req) and len(r.asked) == n                                       # once


def test_nothing_waits_where_the_tree_has_the_state_or_not_even_the_text(rig):
    r = rig(held={"p4"})
    r.nodes[4].component_data[ComponentType.MAMBA].host_value = R.torch.tensor([3])
    _req, verdict = ask(r)
    assert verdict != "declined:state_read_open" and [a[1] for a in r.asked] == [N * PAGE] and not r.store.threads
    other = [90_000 + i for i in range(3 * PAGE)]                                            # a prompt the tree has never seen
    req = Req(rid="new", full_untruncated_fill_ids=other, extra_key=None, matches=0, key_match_depth=0, state_anchor_depth=0)
    seen = []
    r.tree.prefetch_from_storage = lambda rid, node, tokens, *a, **k: seen.append(len(tokens))
    assert r.s._prefetch_kvcache(req) != "declined:state_read_open" and seen == [3 * PAGE - 1]


def test_a_gap_too_small_to_save_anything_asks_for_both_at_once(rig):
    r = rig(held={"p4"}, limit=N * PAGE + 1)
    _req, verdict = ask(r)
    assert verdict != "declined:state_read_open" and [a[1] for a in r.asked] == [0]


def test_mutant_the_switch_at_0_asks_for_the_whole_text(rig, monkeypatch):
    monkeypatch.setenv(sch.STATE_ONLY_ENV, "0")
    r = rig(held={"p4"})
    _req, verdict = ask(r)
    assert verdict != "declined:state_read_open" and [(a[1], a[2]) for a in r.asked] == [(0, len(IDS) - 1)]


def test_a_told_read_never_stands_back(rig):
    r = rig(held={"p4"})
    _req, verdict = ask(r, limit_tokens=4 * PAGE)
    assert verdict != "declined:state_read_open" and [a[1] for a in r.asked] == [0]


def test_a_request_that_left_the_queue_asks_for_nothing(rig):
    r = rig(held={"p4"})
    req, _ = ask(r)
    r.s.waiting_queue.clear()
    r.store.gate.set()
    _wait_done(req)
    r.s._drain_prefetch_progress()
    assert r.asked == []


def test_the_landing_rings_a_loop_that_decodes_beside_it(rig, monkeypatch):
    from flliper.srt.speculative import formhp_round_run_sched as rs

    rung = []
    monkeypatch.setattr(rs, "note_landing", lambda kind, rid=None, rows=0: rung.append((kind, rid)))
    r = rig(held={"p4"})
    req, _ = ask(r)
    assert rung == []
    r.store.gate.set()
    assert _wait_done(req)
    for _ in range(100):
        if rung:
            break
        aar.time.sleep(0.01)
    assert rung == [("prefetch", req.rid)]
