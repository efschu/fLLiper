"""Two requests of one pass with the same beginning in host RAM: the first loads it, the second copies the recurrent state out of the tree's slot.

From the moment a load is queued the tree holds the node's rows and its state slot as the card's own. The second request matches them there and gets a slot of its own, into which the state is copied at the start of the pass --
all layers at once, while the layers of the pass each wait for their own step of the load. Before the copy waited too (SGLang #36743), the second request began with whatever the slot had held before.

Real here: the tree, both pools, the host cache with its controller, the requests' match, the batch's list of copies and the runner's copy. The card is the processor, and what is queued on its load stream happens when somebody waits
for it: the slowest load there can be."""

import contextlib
import logging
import os
import sys
from array import array
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import flliper.srt.managers.cache_controller as cc  # noqa: E402
import flliper.srt.mem_cache.hybrid_cache.hybrid_cache_controller as hcc  # noqa: E402
import flliper.srt.mem_cache.hybrid_cache.hybrid_pool_assembler as asm  # noqa: E402
import flliper.srt.mem_cache.hybrid_cache.mamba_load_dedup as mld  # noqa: E402
import flliper.srt.mem_cache.memory_pool_host as mph  # noqa: E402
import flliper.srt.mem_cache.pool_host.mha as mha  # noqa: E402
import test_unified_radix_cache_unittest as U  # noqa: E402
from flliper.srt.managers.schedule_batch import Req, ScheduleBatch  # noqa: E402
from flliper.srt.mem_cache import mamba_cow_watch as watch  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import EvictParams, InitLoadBackParams, InsertParams, MatchPrefixParams  # noqa: E402
from flliper.srt.mem_cache.common import release_admission_acquired_mamba_slot  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402
from flliper.srt.model_executor.model_runner import ModelRunner  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

BEGINNING = list(range(1, 13))
LAYERS, ATTENTION = 6, (2, 5)
STATES = [i for i in range(LAYERS) if i not in ATTENTION]


class Stream:
    def __init__(self, *a, **k):
        self.work, self.done = [], 0

    def run(self, upto=None):
        while self.done < (len(self.work) if upto is None else upto):
            self.work[self.done]()
            self.done += 1

    synchronize = run

    def wait_event(self, event):
        event.synchronize()                                                       # (what is queued on this stream from here on comes behind it)

    def wait_stream(self, other):
        """(The round in flight is over.)"""


class Card:
    """The device module: streams, events, and the two copies between card and host."""

    def __init__(self):
        card = self
        self.forward = self.now = Stream()

        class Event:
            def __init__(self, *a, **k):
                self.on, self.at = None, 0

            def record(self, stream=None):
                self.on = stream or card.now
                self.at = len(self.on.work)

            def query(self):
                return self.on is None or self.on.done >= self.at

            def synchronize(self):
                if self.on is not None:
                    self.on.run(self.at)

            def wait(self, stream=None):
                """(Between the two streams of the cache: nothing here depends on it.)"""

        self.Event, self.Stream = Event, Stream

    @contextlib.contextmanager
    def stream(self, s):
        before, self.now = self.now, s
        try:
            yield s
        finally:
            self.now = before

    def current_stream(self):
        return self.now

    def transfer_kv_all_layer_direct_lf_pf(self, src_ptrs, dst_ptrs, src_indices, dst_indices, page_size):
        """Card to host: every layer's rows into the pages, [page, layer, ..]."""
        s, d, layers = src_indices.clone(), dst_indices.clone(), len(src_ptrs) // len(dst_ptrs)

        def run():
            for i, a in enumerate(src_ptrs):
                b = dst_ptrs[i // layers]
                b[d, i % layers] = a[s].reshape(b[d, i % layers].shape)

        self.now.work.append(run)

    def transfer_kv_per_layer_direct_pf_lf(self, src_ptrs, dst_ptrs, src_indices, dst_indices, layer_id, page_size):
        """Host to card: one layer out of the pages."""
        s, d = src_indices.clone(), dst_indices.clone()

        def run():
            for a, b in zip(src_ptrs, dst_ptrs):
                b[d] = a[s, layer_id].reshape(b[d].shape)

        self.now.work.append(run)


class World:
    """The hybrid cache with a beginning of :data:`BEGINNING` that has left the card: rows and state lie in host RAM, their places on the card hold somebody else's."""

    def __init__(self, monkeypatch):
        self.card = card = Card()
        for mod in (cc, hcc):
            monkeypatch.setattr(mod, "device_module", card)
        for mod in (mph, mha):
            for copy in ("transfer_kv_all_layer_direct_lf_pf", "transfer_kv_per_layer_direct_pf_lf"):
                monkeypatch.setattr(mod, copy, getattr(card, copy))
        beside = mld.copy_layer                                                    # (the loader's own slot is filled on the card behind the node's: on the load stream like the load)
        monkeypatch.setattr(mld, "copy_layer", lambda *a: card.now.work.append(lambda: beside(*a)))
        pick, states = asm.get_mha_host_pool_cls, asm.MambaPoolHost
        monkeypatch.setattr(asm, "get_mha_host_pool_cls", lambda pool, *a, **k: (lambda *x, **y: pick(pool, *a, **k)(*x, **{**y, "pin_memory": False})))
        monkeypatch.setattr(asm, "MambaPoolHost", lambda *x, **y: states(*x, **{**y, "pin_memory": False}))
        cfg = U.CacheConfig(components=(ComponentType.FULL, ComponentType.MAMBA), num_layers=LAYERS, full_attention_layer_ids=ATTENTION, mamba_cache_size=12, kv_size=64, max_num_reqs=6, max_context_len=64)
        self.tree, self.alloc, self.pool = U.build_fixture(cfg)
        args = U.ServerArgs(model_path="dummy", page_size=1, hicache_io_backend="direct", hicache_write_policy="write_through")
        args._mamba_cache_chunk_size = 64
        U.set_global_server_args_for_scheduler(args)
        self.tree.init_hicache(args, self.tree.cache_init_params)
        self.tree.write_through_threshold, self.tree.load_back_threshold = 1 << 30, 0
        self.cache = self.pool.mamba_pool.mamba_cache
        self._put_away()

    def _put_away(self, tokens=BEGINNING):
        first = self.request("first", tokens)
        self.pool.alloc([first])
        rows, slot = self.alloc.alloc(len(tokens)), first.mamba_pool_idx
        for t in (self.cache.temporal, *self.cache.conv):
            for l in range(len(STATES)):
                t[l, slot] = 10 + l
        self.tree.insert(InsertParams(key=RadixKey(array("q", tokens)), value=rows, mamba_value=slot.unsqueeze(0)))
        node = self.tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens)))).last_device_node
        assert self.tree.write_backup(node, write_back=True) > 0
        self.tree.writing_check(write_back=True)
        self.tree.evict(EvictParams(num_tokens=len(tokens)))
        assert node.evicted and node.backuped
        for t in (self.cache.temporal, *self.cache.conv):
            t.fill_(-3)                                                           # the slots of the card have other owners meanwhile

    def request(self, rid, tokens):
        r = Req(rid, "", array("q", tokens), SamplingParams(temperature=0, max_new_tokens=4))
        return r

    def look_at(self, r):
        """The adder's look at a request: its match, and its own load where the beginning lies in host RAM."""
        r.init_next_round_input(self.tree)
        if r.host_hit_length > 0:
            more, r.last_node = self.tree.init_load_back(InitLoadBackParams(best_match_node=r.best_match_node, host_hit_length=r.host_hit_length, req=r))
            r.prefix_indices = torch.cat([r.prefix_indices, more])

    def a_pass(self, *reqs, refused=None):
        """What the scheduler does with them in one pass, in its order: match, load back, start the load, collect the copies -- and what the runner does in front of its layers. ``refused``: looked at last, and there are no rows
        left for it."""
        self.tree.uniform_avail_floor = int(self.alloc.available_size())          # (published by the scheduler once a turn)
        for r in reqs:
            self.look_at(r)
        if refused is not None:
            self.look_at(refused)
            slot = refused.mamba_pool_idx.item()
            assert release_admission_acquired_mamba_slot(refused, self.tree, site="admission_revert") is True
            free = self.pool.mamba_allocator.free_slots                           # (Form B hands out its few slots in VRAM first: the one that has just come back is the next one)
            self.pool.mamba_allocator.free_slots = torch.cat([free[free == slot], free[free != slot]])
        self.pool.alloc(list(reqs))                                               # (prepare_for_extend: whoever matched nothing gets his slot here)
        batch = SimpleNamespace(req_to_token_pool=self.pool, tree_cache=self.tree)
        load = self.tree.ready_to_load_host_cache()
        ScheduleBatch._collect_deferred_mamba_cow_and_clear(batch, list(reqs))
        self.tree.cache_controller.layer_done_counter.set_consumer(load)
        mode = SimpleNamespace(is_extend=lambda **k: True, is_target_verify=lambda: False, is_draft_extend_v2=lambda: False)
        fb = SimpleNamespace(forward_mode=mode, batch_size=len(reqs), extend_prefix_lens_cpu=None, mamba_clear_indices=batch.mamba_clear_indices, mamba_cow_src_indices=batch.mamba_cow_src_indices,
                             mamba_cow_dst_indices=batch.mamba_cow_dst_indices)
        ModelRunner._maybe_execute_deferred_mamba_cow_and_clear(SimpleNamespace(req_to_token_pool=self.pool, is_draft_worker=False, is_draft_model_runner=False), fb)
        return load

    def state(self, r):
        """What the layers of the pass read as this request's state."""
        got = []
        for l in STATES:
            c = self.pool.mamba2_layer_cache(l)
            got.append([float(t[r.mamba_pool_idx].float().mean()) for t in (c.temporal, *c.conv)])
        return got


@pytest.fixture
def w(monkeypatch):
    monkeypatch.setattr(watch, "WAITS", {"n": 0, "open": 0})
    return World(monkeypatch)


RIGHT = [[10.0 + l] * 2 for l in range(len(STATES))]


def test_alone_it_begins_with_the_state_of_its_beginning(w):
    r = w.request("alone", BEGINNING + [50])
    assert w.a_pass(r) >= 0
    assert w.state(r) == RIGHT


def test_the_second_of_two_begins_with_the_same_state_as_alone(w, caplog):
    """MUTANT: the copy does not wait; the second one begins with what was in the slot before."""
    a, b = w.request("a", BEGINNING + [50]), w.request("b", BEGINNING + [60])
    with caplog.at_level(logging.INFO):
        assert w.a_pass(a, b) >= 0
    assert a.mamba_pool_idx.item() != b.mamba_pool_idx.item()
    assert w.state(b) == RIGHT and w.state(a) == RIGHT
    assert watch.WAITS == {"n": 1, "open": 1} and "STATE-COPY-WAITS n=1 open=1 rid=b" in caplog.text


def test_a_state_that_lies_on_the_card_is_copied_at_once(w):
    """Nothing is loaded for this pass, and nobody waits."""
    w.a_pass(w.request("a", BEGINNING + [50]))
    w.tree.cache_controller.load_stream.run()
    w.tree.loading_check()
    c = w.request("c", BEGINNING + [70])
    assert w.a_pass(c) == -1 and w.state(c) == RIGHT and watch.WAITS["n"] == 0


def test_a_pass_that_loads_for_nobody_but_itself_keeps_loading_beside_its_layers(w):
    """The request that loads gets the state into its own slot, there is no copy: each layer waits for its own step alone. MUTANT: the wait stands in front of every pass."""
    r = w.request("alone", BEGINNING + [50])
    w.a_pass(r)
    loads = w.tree.cache_controller.load_stream
    assert loads.done == 0
    w.pool.mamba2_layer_cache(STATES[0])
    assert 0 < loads.done < len(loads.work)


def test_a_slot_given_back_behind_a_load_is_not_filled_any_more(w, caplog):
    """A long prompt is being read, a short new question fits beside it, and a follow-up question whose beginning lies in host RAM does not: it is refused when its load is queued. Its slot goes to the short question of the same
    pass. MUTANT: the load fills it all the same, and the short question goes on from the other conversation's state."""
    short, follow = w.request("short", [90, 91, 92]), w.request("follow", BEGINNING + [50])
    with caplog.at_level(logging.INFO):
        assert w.a_pass(short, refused=follow) >= 0
    assert "STATE-LOAD-FORGOTTEN rid=follow site=admission_revert" in caplog.text and "NOT FOUND" not in caplog.text
    assert w.state(short) == [[0.0, 0.0]] * len(STATES)
    assert w.a_pass(follow) == -1 and w.state(follow) == RIGHT                    # its next pass finds rows and state on the card


def test_a_load_that_is_not_found_for_a_slot_is_named(w, caplog, monkeypatch):
    """The net below: a wrong answer would come without a word otherwise."""
    monkeypatch.setattr(w.tree.cache_controller, "forget_state_into", lambda slot: 0)
    with caplog.at_level(logging.INFO):
        w.a_pass(w.request("short", [90, 91, 92]), refused=w.request("follow", BEGINNING + [50]))
    assert "STATE-LOAD-FORGOTTEN NOT FOUND rid=follow" in caplog.text


def test_the_mark_of_an_earlier_slot_is_not_the_next_ones(w, caplog):
    """A request whose first slot was filled by a load comes back to the queue, finds its beginning on the card and is refused: nothing was loaded for the slot it has drawn now. MUTANT: the mark of the first one names a loss."""
    w.a_pass(w.request("first", BEGINNING + [50]))
    w.tree.cache_controller.load_stream.run()
    w.tree.loading_check()
    back = w.request("back", BEGINNING + [60])
    back.mamba_loadback_anchor_adopted = True
    with caplog.at_level(logging.INFO):
        w.a_pass(w.request("short", [90, 91, 92]), refused=back)
    assert "STATE-LOAD-FORGOTTEN" not in caplog.text and back.mamba_pool_idx is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
