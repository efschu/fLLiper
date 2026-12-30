"""formhp-cacheback3-1111 INSTRUMENT ANCHOR-KEPT-LEAVES: a Mamba anchor that the two-anchor rule KEEPS (anchored, not taken by the cap) leaving a tier
is named with its caller chain (site / at / via), depth, round/end flags and the copy that survives. Log only. hf6a 19:18: the kept N-1 anchor of
depth 119872 was gone without a cap line. Real hybrid UnifiedRadixCache (CPU) through the real eviction funnel."""
from __future__ import annotations

import importlib.util
import logging
import os
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.mem_cache import mamba_evict_probe as P  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import InsertParams  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType, EvictLayer  # noqa: E402

_B = os.path.join(os.path.dirname(__file__), "_hybrid_tree_builder.py")
_spec = importlib.util.spec_from_file_location("_t_build_kept_cb3", _B)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
MAMBA = ComponentType.MAMBA


class _Lines:
    def __enter__(self):
        self.msgs = []
        outer = self

        class H(logging.Handler):
            def emit(self, r):
                outer.msgs.append(r.getMessage())

        self.h = H(level=logging.INFO)
        self.lg = logging.getLogger("flliper.srt.mem_cache.mamba_evict_probe")
        self.prev = self.lg.level
        self.lg.setLevel(logging.INFO)
        self.lg.addHandler(self.h)
        return self.msgs

    def __exit__(self, *a):
        self.lg.removeHandler(self.h)
        self.lg.setLevel(self.prev)


def _tree():
    cache, pool, kalloc = T._build()
    toks = list(range(1000, 1128))
    for k in (1, 2):
        slot = pool.mamba_allocator.alloc(1)
        cache.insert(InsertParams(key=RadixKey(array("q", toks[:k * 64])), value=kalloc.alloc(k * 64), mamba_value=slot.reshape(1)))
    nodes, n = [], cache.root_node
    while n.children:
        n = list(n.children.values())[0]
        nodes.append(n)
    return cache, nodes


def _evict(cache, node):
    cache._evict_component_and_detach_lru(node, cache.components[MAMBA], target=EvictLayer.DEVICE, tracker=None)


def test_a_kept_anchor_leaving_the_device_is_named_with_caller_and_depth():
    P._KEPT_N[0] = 0
    cache, nodes = _tree()
    node = nodes[1]
    node._pdflip_anchored = True
    node._pdflip_round_anchor = True
    with _Lines() as m:
        _evict(cache, node)
    line = [x for x in m if "ANCHOR-KEPT-LEAVES" in x]
    assert line, m
    assert "leave=device" in line[0] and "depth=128" in line[0] and "round=1" in line[0] and "via=" in line[0] and "_evict" in line[0]


def test_a_capped_or_unanchored_node_is_not_named():
    cache, nodes = _tree()
    nodes[0]._pdflip_anchored = True
    nodes[0]._pdflip_capped = True       # taken by the rule itself: its release is the rule's
    with _Lines() as m:
        _evict(cache, nodes[0])
        _evict(cache, nodes[1])          # never anchored
    assert not [x for x in m if "ANCHOR-KEPT-LEAVES" in x]


def test_switch_off_names_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_MAMBA_EVICT_PROBE", "0")
    cache, nodes = _tree()
    nodes[1]._pdflip_anchored = True
    with _Lines() as m:
        _evict(cache, nodes[1])
    assert not [x for x in m if "ANCHOR-KEPT-LEAVES" in x]


def test_mutant_is_kept_always_false_names_nothing(monkeypatch):
    """MUTANT: the first test is red when the kept test never fires."""
    cache, nodes = _tree()
    nodes[1]._pdflip_anchored = True
    monkeypatch.setattr(P, "is_kept", lambda node: False)
    with _Lines() as m:
        _evict(cache, nodes[1])
    assert not [x for x in m if "ANCHOR-KEPT-LEAVES" in x]


def test_a_fork_anchor_is_named_with_fork_1():
    """hf6i: 51 of 53 kvdown_l2 re-prefills end at a branching point; a fork anchor (kept by the cap) that leaves must show up, with fork=1."""
    P._KEPT_N[0] = 0
    cache, nodes = _tree()
    nodes[1]._pdflip_fork = True         # not 'anchored' by the holder flag, but a fork
    with _Lines() as m:
        _evict(cache, nodes[1])
    line = [x for x in m if "ANCHOR-KEPT-LEAVES" in x]
    assert line and "fork=1" in line[0]


def test_the_line_names_whether_the_state_had_a_copy_and_what_the_k15_save_answered():
    """linec 12.11. (hf7d: store_miss_unsecured with the SECURE-FIRST line missing): host_after=0 / l3_present are not the state's copy -- the line carries ``state_secured`` (host / mark / slot / no) and ``k15`` (what the
    K15 save before the tombstone answered for this node, ``none`` where it was not asked, e.g. a leaf eviction)."""
    P._KEPT_N[0] = 0
    cache, nodes = _tree()
    node = nodes[1]
    node._pdflip_anchored = True
    with _Lines() as m:
        _evict(cache, node)
    line = [x for x in m if "ANCHOR-KEPT-LEAVES" in x][0]
    assert "state_secured=?" in line and "k15=none k15_age_s=-" in line, line      # the stub tree has no anchor store to ask
    P._KEPT_N[0] = 0
    cache2, nodes2 = _tree()
    n2 = nodes2[1]
    n2._pdflip_anchored = True
    n2.pdflip_anchor_secured = True
    n2._pdflip_k15_result = ("write_pending", 0.0)
    with _Lines() as m2:
        _evict(cache2, n2)
    line2 = [x for x in m2 if "ANCHOR-KEPT-LEAVES" in x][0]
    assert "state_secured=mark" in line2 and "k15=write_pending k15_age_s=" in line2, line2


def test_the_store_is_asked_directly_held_wins_over_the_flag_and_a_stale_mark_is_named():
    """review H1/H2: ``held`` = mp.anchor_held(last page hash) asked at the leave; a set flag the store contradicts is ``mark_only``; no flag and the store says no is ``no``."""
    for flag, held, want in ((False, True, "state_secured=held"), (True, False, "state_secured=mark_only"), (False, False, "state_secured=no"), (True, True, "state_secured=held")):
        P._KEPT_N[0] = 0
        cache, nodes = _tree()
        n = nodes[1]
        n._pdflip_anchored = True
        n.pdflip_anchor_secured = flag
        n.hash_value = ["h0", "h1"]
        asked = []
        cache._pdflip_mamba_pool = lambda held=held, asked=asked: type("MP", (), {"anchor_held": staticmethod(lambda h: (asked.append(h), held)[1])})()
        with _Lines() as m:
            _evict(cache, n)
        line = [x for x in m if "ANCHOR-KEPT-LEAVES" in x][0]
        assert want + " " in line and asked and set(asked) == {"h1"}, (want, line, asked)


def test_holder_census_counts_the_tree_states_by_role_without_a_device_read_and_the_statecache_line_carries_it(monkeypatch):
    """linec 12.11. (hf7d: the 160 host ids of the state pool were all taken, strict_evicted 1036, nobody knows who holds them): the FORMHP-STATECACHE line carries ``holders[...]`` -- tree device states by role from one
    LRU walk (read only), the ids used from the lagged census, the pins estimated from the active requests, the rest unknown."""
    from flliper.srt import formhp_statecache as SC

    cache, nodes = _tree()
    a, b = nodes[0], nodes[1]
    a._pdflip_anchored = True
    a._pdflip_round_anchor = True
    b._pdflip_anchored = True
    b._pdflip_final_anchor = True
    c = P.holder_census(cache)
    assert c["total"] == 2 and c["round"] == 1 and c["final"] == 1 and c["extra"] == 0, c
    b._pdflip_final_anchor = False
    b._pdflip_anchored = False
    b._pdflip_capped = True
    assert P.holder_census(cache)["capped"] == 1
    b._pdflip_capped = False
    assert P.holder_census(cache)["extra"] == 1, "a state with no role in the rule"
    cache.component_protected_size_[MAMBA] = 1                      # a locked state leaves the evictable list: counted from the protected size
    assert P.holder_census(cache)["locked"] == 1 and P.holder_census(cache)["total"] == 3
    txt = P.holder_text(cache, host_ids_used=100, hot_ids_used=8, active_reqs=8)
    assert "tree_states=3" in txt and "ids_used=108" in txt and "pins_est=32" in txt and "rest_unknown=73" in txt, txt
    assert P.holder_text(object()) == "holders=?", "no tree / no list: named, never raised"
    # the line
    alloc = type("A", (), {"available_size": lambda self: 3, "_strict_counters": {"strict_evicted": 7}, "_hot_lb": 1, "_cold_lb": 0})()
    monkeypatch.setattr(SC, "_STATE", {"allocator": alloc, "counters": {"hot_alloc": 1, "probed": 1, "cold_active": 0}, "hot": 9, "slots": 170, "census_vals": (1, 0), "probes": []})
    line = SC.status_line(tree=cache, sched=type("S", (), {})())
    assert "holders[tree_states=3" in line and "ids_used=" in line and line.startswith(SC.MARK), line
    assert "holders[" not in SC.status_line(), "without a tree the line is the old one"


def test_a_taken_node_with_stale_role_flags_counts_as_capped_not_as_final_or_round():
    """linec 12.11. (design of the full-arena path): the cap's take sets ``_pdflip_capped`` but never clears ``_pdflip_final_anchor`` / ``_pdflip_round_anchor`` (the next round's mark does not unset the old one): a taken node with such a
    flag must not be counted as a holder of that role."""
    from flliper.srt.mem_cache.mamba_evict_probe import node_role

    class N:
        pass

    n = N()
    n._pdflip_final_anchor = True
    n._pdflip_round_anchor = True
    assert node_role(n) == "final"
    n._pdflip_capped = True
    assert node_role(n) == "capped"
    m = N()
    m._pdflip_fork = True
    m._pdflip_capped = True
    assert node_role(m) == "capped"
    assert node_role(N()) == "extra"


def test_a_displace_line_names_the_victims_role_and_session_and_is_written_for_every_displace_within_a_rate_bound(monkeypatch):
    """qwen 89 (hf7d3): victim_rid is empty on every untagged / foreign victim and for_rid None at a turn end, so ``victim.rid != for_rid`` never held and only the first 16 / every 64th DISPLACE was written -- consequences
    could be joined by time window only. The line carries ``role`` (node_role) and ``session`` (the first node past the shared ~18.5k head on the victim's path); the sampling is a token bucket."""
    import types

    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as U

    root = types.SimpleNamespace(parent=None, key=[], id=0)
    head = types.SimpleNamespace(parent=root, key=list(range(18432)), id=1)               # inside the shared head
    s1 = types.SimpleNamespace(parent=head, key=list(range(4096)), id=2)                  # session 1's first node past the head (18432 + 4096 >= 20480)
    s1b = types.SimpleNamespace(parent=s1, key=list(range(2048)), id=3, _pdflip_round_anchor=True)
    s2 = types.SimpleNamespace(parent=head, key=list(range(4096)), id=7)
    s2b = types.SimpleNamespace(parent=s2, key=list(range(512)), id=8, _pdflip_fork=True)
    tree = types.SimpleNamespace(root_node=root)
    assert U._displace_victim_fields(tree, s1b) == ("round", "2")
    assert U._displace_victim_fields(tree, s2b) == ("fork", "7"), "another session: another key"
    assert U._displace_victim_fields(tree, s1) == ("extra", "2"), "the first node past the head names itself"
    assert U._displace_victim_fields(tree, head) == ("extra", "head")
    assert U._displace_victim_fields(object(), s1) == ("extra", "?"), "an unreadable tree: the role stays, the session is named ?, never raised"
    # the token bucket: a burst passes, a flood is cut, time refills
    U._displace_bucket[:] = [32.0, 0.0]
    t = [100.0]
    monkeypatch.setattr("flliper.srt.mem_cache.unified_radix_cache.time.monotonic", lambda: t[0])
    ok = sum(1 for _ in range(100) if U._displace_line_ok())
    assert 30 <= ok <= 34, ok
    t[0] += 1.0
    assert sum(1 for _ in range(10) if U._displace_line_ok()) == 5, "5 per second"
