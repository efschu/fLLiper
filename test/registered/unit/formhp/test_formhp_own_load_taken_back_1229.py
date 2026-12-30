# SPDX-License-Identifier: Apache-2.0
"""A pass that has begun to load the rows and the state of its request out of host RAM, and is then taken back because no pages are left for its new rows. CPU only, on a card whose streams run when somebody waits for them.

From the moment a load is queued the tree holds the rows as rows of the card. The pass that comes next therefore loads nothing and is told to wait for nobody: before the way back waited for the load itself, it read rows that had not
come yet, and the load went on writing into a state slot that belonged to somebody else by then. Real here: both controllers' ``start_loading``, their counter and its events, what the next pass is told (``wake_preload.consumer_index``),
the preload's word and the way back (``prefill_oom_retreat.retreat``)."""

import contextlib
import logging
import os
import pathlib
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

import flliper.srt.managers.cache_controller as cc  # noqa: E402
import flliper.srt.mem_cache.hybrid_cache.hybrid_cache_controller as hcc  # noqa: E402
from flliper.srt import formhp_preload as FP  # noqa: E402
from flliper.srt.mem_cache import common as mc  # noqa: E402
from flliper.srt.pdflip import pp_slot_fidelity as SF  # noqa: E402
from flliper.srt.pdflip import prefill_oom_retreat as R  # noqa: E402
from flliper.srt.pdflip import wake_preload as WP  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

LAYERS, ROWS, SLOTS = 3, 32, 4
NODE, OWN = 1, 2                                       # the state slots of the tree's node and of the request


class Stream:
    """What is queued here happens when somebody waits for it, or when the card gets there (``run``)."""

    def __init__(self):
        self.work, self.done = [], 0

    def run(self, upto=None):
        while self.done < (len(self.work) if upto is None else upto):
            self.work[self.done]()
            self.done += 1

    def open(self):
        return self.done < len(self.work)

    def wait_stream(self, other):
        """(The round in flight is over.)"""


class World:
    """One host cache, one card, one request whose first rows and state lie in host RAM."""

    def __init__(self, monkeypatch, kind):
        self.stream = self.now = Stream()
        world = self

        class Event:
            waits = 0

            def __init__(self):
                self.at = None

            def record(self, stream=None):
                self.at = len(world.now.work)

            def query(self):
                return self.at is None or world.stream.done >= self.at

            def synchronize(self):
                Event.waits += 1
                world.stream.run(self.at or 0)

            def wait(self, stream):
                pass

        @contextlib.contextmanager
        def on(stream):
            yield stream

        self.Event = Event
        self.host = torch.arange(LAYERS * ROWS).view(LAYERS, ROWS) + 1000
        self.card, self.state = torch.full((LAYERS, ROWS), -1), torch.full((LAYERS, SLOTS), -1)
        self.rows = torch.tensor([4, 5, 6, 7])
        op = types.SimpleNamespace(host_indices=torch.arange(4), device_indices=self.rows, node_ids=[77], pool_transfers=None)
        for mod in (cc, hcc):
            monkeypatch.setattr(mod, "device_module", types.SimpleNamespace(stream=on, Event=Event))
            monkeypatch.setattr(mod, "consume_gate", lambda *a, **k: True)
            monkeypatch.setattr(mod, "CacheOperation", types.SimpleNamespace(merge_ops=lambda q: op))
        cls = {"plain": cc.HiCacheController, "hybrid": hcc.HybridCacheController}[kind]
        ctl = self.ctl = cls.__new__(cls)
        ctl.load_queue, ctl.ack_load_queue, ctl.layer_done_counter = [op], [], cc.LayerDoneCounter(LAYERS)
        ctl.load_stream, ctl.load_fence_stream, ctl.layer_num, ctl.io_backend = self.stream, Stream(), LAYERS, "direct"
        ctl.mem_pool_device, ctl.draft_tier_armed, ctl._dcp_kv_transfer_pairs = types.SimpleNamespace(), lambda what: False, lambda h, d: (h, d)
        ctl.mem_pool_host = types.SimpleNamespace(transfer_layer_domain=LAYERS, load_to_device_per_layer=self.copy)
        ctl.move_indices, ctl.move_hybrid_indices = lambda h, d: (h, d), lambda o: (o.host_indices, o.device_indices, None)
        ctl._record_transfer_indices_on_stream = lambda *a, **k: None
        self.tree = types.SimpleNamespace(cache_controller=ctl, ready_to_load_host_cache=ctl.start_loading, **{SF.FLOOR_LOCAL_PP_ATTR: True})
        self.req = types.SimpleNamespace(rid="conversation", mamba_pool_idx=OWN, full_untruncated_fill_ids=list(range(6)), prefix_indices=self.rows, inflight_middle_chunks=0, reset_for_retract=lambda: None)
        self.sched = s = types.SimpleNamespace(_formhp_solo=True, ps=types.SimpleNamespace(pp_rank=0, tp_size=1, pp_size=1), tree_cache=self.tree, waiting_queue=[], chunked_req=None, anchor_tails=None, running_batch=None,
                                               max_total_num_tokens=ROWS)
        s._add_request_to_queue = lambda r, is_retracted=False: s.waiting_queue.append(r)
        self.given = []                                # was the load still writing when the request gave its slot back?
        monkeypatch.setattr(mc, "release_kv_cache", lambda r, tree, is_insert=True: self.given.append(self.stream.open()))

    def copy(self, pool, host_rows, rows, layer, io_backend, pool_transfers=None):
        def run():
            self.card[layer, rows] = self.host[layer, host_rows]
            self.state[layer, NODE] = self.state[layer, OWN] = 500 + layer

        self.now.work.append(run)

    def told(self):
        """What the scheduler tells a pass to wait for."""
        return WP.consumer_index(self.tree, self.tree.ready_to_load_host_cache())

    def back(self, batch):
        exc = mc.PrefillOutOfPages("no pages", need=2, free=0, evictable_reported=0, evictable_paid=0, evict_asked=2)
        return R.retreat(self.sched, exc, batch, [self.req], types.SimpleNamespace(new_chunked_req=None, new_anchor_tails=None))


@pytest.fixture(params=["plain", "hybrid"])
def w(request, monkeypatch):
    monkeypatch.delenv(R.FORMHP_DEFER_ENV, raising=False)
    return World(monkeypatch, request.param)


def test_the_next_pass_reads_rows_that_have_come(w, caplog):
    """MUTANT: the pass goes back at once; the next one is told to wait for nobody, and its rows and its state are not there."""
    batch = types.SimpleNamespace(hicache_consumer_index=w.told())
    assert batch.hicache_consumer_index == 0 and w.stream.open() and w.card.max() == -1          # (0 is a load like any other)
    with caplog.at_level(logging.WARNING):
        assert w.back(batch) is True
    assert w.sched.waiting_queue == [w.req] and "own_load_ms=" in caplog.text
    assert w.told() == -1
    assert torch.equal(w.card[:, w.rows], w.host[:, :4]) and w.state[:, NODE].tolist() == [500, 501, 502]


def test_nothing_writes_into_a_slot_that_was_given_back(w):
    """MUTANT: the slot goes to another request, which begins with an empty state -- and the load that is still under way fills it with the first one's."""
    batch = types.SimpleNamespace(hicache_consumer_index=w.told())
    assert w.back(batch) is True and w.given == [False]
    w.state[:, OWN] = 0
    w.stream.run()
    assert w.state[:, OWN].tolist() == [0] * LAYERS


def test_the_load_of_the_preload_goes_on(w):
    """It is no part of the pass: no request is admitted that stands on its nodes, and the next pass is told to wait for it. MUTANT: the scheduler's thread, and every answer, stands until it has ended."""
    first = w.told()
    w.sched._fp_books = {"flight": {"rid": "conversation"}, "producer": first}
    assert FP.producer_under_way(w.sched) == first
    assert w.back(types.SimpleNamespace(hicache_consumer_index=first)) is True
    assert w.stream.open() and w.Event.waits == 0
    FP.restore_producer(w.sched)
    assert w.told() == first
    w.sched._fp_books["flight"] = None                 # it has landed: from here on a pass with that number has begun its own
    assert FP.producer_under_way(w.sched) == -1
    assert w.back(types.SimpleNamespace(hicache_consumer_index=first)) is True and not w.stream.open()


@pytest.mark.parametrize("batch", [None, types.SimpleNamespace(), types.SimpleNamespace(hicache_consumer_index=-1), types.SimpleNamespace(hicache_consumer_index=None)])
def test_a_pass_without_a_load_waits_for_nothing(w, batch):
    w.told()                                           # (somebody else's is under way)
    assert w.back(batch) is True and w.stream.open() and w.Event.waits == 0


def test_a_way_back_that_is_not_taken_waits_for_nothing(w, monkeypatch):
    monkeypatch.setenv(R.FORMHP_DEFER_ENV, "0")
    assert w.back(types.SimpleNamespace(hicache_consumer_index=w.told())) is False
    assert w.stream.open() and w.given == []


# ------------------------------------------------------------------------------------------------- the prompt group of the flip forms: a stage empties its slot
def _stage(w, monkeypatch, batch):
    """A stage behind the first one, with a batch it has made and not launched; the real own void on it. -> (the stage, was the load still under way when its request was parked?)"""
    from flliper.srt.managers import scheduler_pp_mixin as PM

    none, parked = types.SimpleNamespace(free=lambda *a, **k: None), []
    s = types.SimpleNamespace(tree_cache=w.tree, mbs=[None, batch, None], mb_metadata=[None] * 3, running_mbs=[None] * 3, _pp_chunked_req_before_by_slot=[None] * 3, chunked_req=None, waiting_queue=[], req_to_token_pool=none,
                              token_to_kv_pool_allocator=none)
    for name in ("_pp_void_own_batch", "_pp_slot_holds_unconsumed_launch"):
        setattr(s, name, types.MethodType(getattr(PM.SchedulerPPMixin, name), s))
    monkeypatch.setattr(PM, "pp_park_voided_batch_member", lambda sched, req, mb_id, route: parked.append(w.stream.open()) or PM.VOID_PARK_QUEUED)
    return s, parked


def test_a_stage_that_empties_its_slot_waits_for_the_load_of_the_batch(w, monkeypatch):
    """The first stage's pass is void, or it launched none for this slot: the stage's own batch goes, its request is parked with its rows and is read by the next pass. MUTANT: nobody waits for the load."""
    s, parked = _stage(w, monkeypatch, types.SimpleNamespace(reqs=[w.req], hicache_consumer_index=w.told()))
    assert w.stream.open()
    assert s._pp_void_own_batch(1) is True
    assert s.mbs[1] is None and parked == [False]
    assert w.told() == -1 and torch.equal(w.card[:, w.rows], w.host[:, :4]) and w.state[:, NODE].tolist() == [500, 501, 502]


def test_a_stage_waits_for_nothing_else(w, monkeypatch):
    """Not for an empty slot, not for a batch without a load, and not in a slot that keeps its batch because it is launched."""
    first = w.told()
    s, parked = _stage(w, monkeypatch, types.SimpleNamespace(reqs=[w.req], hicache_consumer_index=-1))
    assert s._pp_void_own_batch(0) is False and s._pp_void_own_batch(1) is True
    s, _parked = _stage(w, monkeypatch, types.SimpleNamespace(reqs=[w.req], hicache_consumer_index=first))
    s._pp_launched_pending = {1}
    assert s._pp_void_own_batch(1) is False and s.mbs[1] is not None
    assert w.stream.open() and w.Event.waits == 0


def test_the_scheduler_hands_over_the_batch_that_knows_the_load():
    import flliper.srt.managers.scheduler as S

    src = pathlib.Path(S.__file__).read_text(encoding="utf-8")
    at = src.index("new_batch.hicache_consumer_index = ")
    assert at < src.index("new_batch.prepare_for_extend()", at) < src.index("except PrefillOutOfPages as _oom:", at) < src.index("self, _oom, new_batch, can_run_list, adder", at)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
