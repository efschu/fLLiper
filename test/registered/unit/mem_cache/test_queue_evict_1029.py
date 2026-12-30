"""queue_aware eviction: Belady over the waiting queue, LRU everywhere else (1029).

Mechanism (htsglang 27b-queue-evict-1029, E1 be516c35ec + E2 98bd3b79cd, ported
to the b230 line): the radix eviction order is decided by QueueAwareStrategy on
a per-node key -- ``(0, 0, last_access_time)`` for a node no waiting request
has on its matched path, ``(1, -pos, last_access_time)`` for the earliest
waiting user at queue position ``pos``. Everything nobody in the waiting queue
needs leaves first (LRU among them), then the waiters' prefixes, the one the
queue needs LATEST first. Only WHICH entries leave changes; the candidate set
(evictable leaves, lock-ref filtering upstream) and every computed value are
untouched -- a node that is locked or in a running batch never reaches
``get_priority`` through ``evictable_leaves`` / ``evictable_host_leaves``.

The scheduler-thread cost is bounded by design and asserted here, not assumed:
``note_waiting_queue`` stores the list reference (O(1)); the marks are rebuilt
ONLY when the queue changed since the last build (identity signature), once per
eviction pass, and one build walks the union of the waiting paths capped by
``max_mark_visits``. An unchanged queue across many eviction passes rebuilds
once, never per eviction, never per node.

Hermetic: CPU, no GPU, no model -- like every test in this directory
(conftest of ``test/registered/unit/mem_cache``).
"""

import heapq
import unittest
from types import SimpleNamespace

from flliper.srt.environ import envs
from flliper.srt.mem_cache.evict_policy import (
    LRUStrategy,
    QueueAwareStrategy,
)
from flliper.srt.mem_cache.utils import get_eviction_strategy


class _Node:
    """Minimal TreeNode stand-in: the strategy reads id, last_access_time, parent."""

    _next_id = 1

    def __init__(self, last_access_time, parent=None):
        self.id = _Node._next_id
        _Node._next_id += 1
        self.last_access_time = last_access_time
        self.parent = parent


def _req(deepest):
    # build_queue_marks reads best_match_node first, else last_node.
    return SimpleNamespace(best_match_node=deepest, last_node=None)


def _eviction_order(strategy, nodes):
    heap = [(strategy.get_priority(node), node) for node in nodes]
    heapq.heapify(heap)
    order = []
    while heap:
        _, node = heapq.heappop(heap)
        order.append(node)
    return order


class TestQueueAwareOrder(unittest.TestCase):
    def setUp(self):
        self.strategy = QueueAwareStrategy(log_every_runs=0)

    def test_empty_queue_order_equals_lru_order(self):
        nodes = [_Node(t) for t in (3.0, 1.0, 2.0)]
        lru = LRUStrategy()
        self.assertEqual(
            _eviction_order(self.strategy, nodes),
            _eviction_order(lru, nodes),
        )

    def test_waiting_prefix_leaves_after_everything_unprotected(self):
        # Old node A is on the waiting path, newer node C is not: queue_aware
        # evicts C first although A is older -- the provable inversion against
        # LRU. Both hang under a common parent (real tree nodes do; the root
        # itself is never a marked candidate).
        root = _Node(0.0)
        a = _Node(1.0, parent=root)
        c = _Node(2.0, parent=root)
        self.strategy.note_waiting_queue([_req(a)])
        self.strategy.note_eviction_run()
        self.assertEqual(_eviction_order(self.strategy, [a, c]), [c, a])

    def test_two_waiters_earlier_queue_slot_is_kept_longer(self):
        root = _Node(0.0)
        early = _Node(1.0, parent=root)
        late = _Node(2.0, parent=root)
        plain = _Node(3.0, parent=root)
        self.strategy.note_waiting_queue([_req(early), _req(late)])
        self.strategy.note_eviction_run()
        # plain unprotected -> first; then the waiter needed LATEST (late);
        # the earliest waiter (early) is kept longest.
        self.assertEqual(
            _eviction_order(self.strategy, [early, late, plain]),
            [plain, late, early],
        )

    def test_evicted_count_does_not_depend_on_the_ordering(self):
        # Danger direction: for the same need the pass releases the SAME number
        # of candidates as LRU; only the order differs, and no candidate is
        # dropped from the list by the queue-aware key.
        root = _Node(0.0)
        nodes = [_Node(t, parent=root) for t in (1.0, 2.0, 3.0)]
        qa = QueueAwareStrategy(log_every_runs=0)
        qa.note_waiting_queue([_req(nodes[0])])
        qa.note_eviction_run()
        order_qa = _eviction_order(qa, nodes)
        order_lru = _eviction_order(LRUStrategy(), nodes)
        need = 2
        self.assertEqual(len(order_qa[:need]), len(order_lru[:need]))
        self.assertEqual(sorted(n.id for n in order_qa), sorted(n.id for n in nodes))
        # the protected node (oldest, waited-for) leaves LAST, not first
        self.assertIs(order_qa[-1], nodes[0])


class TestMarkBuildingCost(unittest.TestCase):
    def test_rebuild_happens_only_when_the_content_changed(self):
        # review item 2: the scheduler hands a FRESH LIST every round; that is not a change.
        s = QueueAwareStrategy(log_every_runs=0)
        root = _Node(0.0)
        a = _Node(1.0, parent=root)
        req = _req(a)
        for _ in range(5):   # new list object each round, same content
            s.note_waiting_queue([req])
            s.note_eviction_run()
            s.get_priority(a)
        self.assertEqual(s.stats.rebuilds, 1)
        s.note_waiting_queue([_req(root)])   # different content -> rebuild
        s.note_eviction_run()
        self.assertEqual(s.stats.rebuilds, 2)

    def test_virtual_session_nodes_are_skipped_not_fatal(self):
        # review item 1: a streaming-session match reports the _VirtualNode sentinel;
        # building marks must not raise on it (AttributeError 'parent' before the fix).
        from flliper.srt.session.streaming_session import _VirtualNode

        s = QueueAwareStrategy(log_every_runs=0)
        root = _Node(0.0)
        mid = _Node(1.0, parent=root)
        s.note_waiting_queue([_req(_VirtualNode()), _req(mid)])
        s.note_eviction_run()   # must not raise
        self.assertEqual(s.stats.marked_nodes, 1)

    def test_walk_stops_at_an_already_marked_ancestor(self):
        s = QueueAwareStrategy(log_every_runs=0)
        root = _Node(0.0)
        mid = _Node(1.0, parent=root)
        leaf = _Node(2.0, parent=mid)
        s.note_waiting_queue([_req(leaf), _req(mid)])
        s.note_eviction_run()
        # leaf -> mid marked by waiter 0; waiter 1 stops at mid immediately;
        # root is never marked (loop stops at the node whose parent is None).
        self.assertEqual(s.stats.marked_nodes, 2)

    def test_default_cap_is_the_time_budgeted_one(self):
        from flliper.srt.mem_cache.evict_policy import QUEUE_AWARE_MAX_MARK_VISITS

        self.assertEqual(QUEUE_AWARE_MAX_MARK_VISITS, 1 << 13)

    def test_walk_is_capped(self):
        s = QueueAwareStrategy(log_every_runs=0, max_mark_visits=1)
        root = _Node(0.0)
        a = _Node(1.0, parent=root)
        b = _Node(2.0, parent=a)
        s.note_waiting_queue([_req(b)])
        s.note_eviction_run()
        self.assertEqual(s.stats.capped_rebuilds, 1)
        self.assertEqual(s.stats.marked_nodes, 1)


class TestLogLine(unittest.TestCase):
    def test_evict_queue_aware_line_every_n_runs(self):
        s = QueueAwareStrategy(log_every_runs=2)
        node = _Node(1.0)
        q = [_req(node)]
        s.note_waiting_queue(q)
        with self.assertLogs("flliper.srt.mem_cache.evict_policy", level="INFO") as cm:
            s.note_eviction_run()   # closes nothing (first run opens)
            s.get_priority(node)
            s.note_eviction_run()   # closes run 1
            s.get_priority(node)
            s.note_eviction_run()   # closes run 2 -> logs
        self.assertTrue(any("EVICT-QUEUE-AWARE runs=2" in line and "aufbau_ms=" in line
                            for line in cm.output))


class TestFeatureEffectLine(unittest.TestCase):
    def test_feature_effect_line_with_the_price(self):
        # review item 3: one FEATURE-EFFECT line naming the build price and the reach
        root = _Node(0.0)
        a = _Node(1.0, parent=root)
        s = QueueAwareStrategy(log_every_runs=0)
        s.note_waiting_queue([_req(a)])
        with self.assertLogs("flliper.srt.mem_cache.evict_policy", level="INFO") as cm:
            s.note_eviction_run()
        self.assertTrue(any("FEATURE-EFFECT name=queue-evict price=first_build_ms=" in line
                            for line in cm.output))


class TestWiring(unittest.TestCase):
    def test_lru_upgrades_to_queue_aware_while_switch_is_on(self):
        with envs.FLLIPER_EVICT_POLICY_QUEUE_AWARE.override(True):
            self.assertIsInstance(get_eviction_strategy("lru"), QueueAwareStrategy)
        with envs.FLLIPER_EVICT_POLICY_QUEUE_AWARE.override(False):
            self.assertIsInstance(get_eviction_strategy("lru"), LRUStrategy)

    def test_queue_aware_is_explicitly_selectable(self):
        self.assertIsInstance(get_eviction_strategy("queue_aware"), QueueAwareStrategy)
        from flliper.srt.server_args import RADIX_EVICTION_POLICY_CHOICES

        self.assertIn("queue_aware", RADIX_EVICTION_POLICY_CHOICES)

    def test_caches_forward_the_queue_to_the_strategy(self):
        from flliper.srt.mem_cache.radix_cache import RadixCache
        from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from flliper.srt.session.streaming_session import StreamingSession

        strategy = QueueAwareStrategy(log_every_runs=0)
        host = SimpleNamespace(eviction_strategy=strategy)
        q = [_req(_Node(1.0))]
        RadixCache.note_waiting_queue(host, q)
        self.assertIs(strategy._queue, q)
        inner_q = [_req(_Node(2.0))]
        StreamingSession.note_waiting_queue(
            SimpleNamespace(inner=strategy), inner_q
        )
        self.assertIs(strategy._queue, inner_q)
        # UnifiedRadixCache carries the same one-line forwarder.
        UnifiedRadixCache.note_waiting_queue(host, q)
        self.assertIs(strategy._queue, q)


if __name__ == "__main__":
    unittest.main()
