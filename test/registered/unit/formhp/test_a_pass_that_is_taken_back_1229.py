# SPDX-License-Identifier: Apache-2.0
"""A prompt pass that is taken back, and a request that comes a second time: what several parts of the server do to the same pass. Each of them has tests of its own; here they meet.

* A pass finds no memory for the index keys of its prefix (FORMHP-KEYS-REST) after it has begun to load a part of its prompt out of host RAM. It goes the one way back (pdflip/prefill_oom_retreat), and that waits for the load first.
* An answer with penalties is retracted in its middle. Its next pass reads the answer as well, which nobody foresees: it is booked for what it reads (ChunkFit.book_launch), and the seat's tables hold every token of the answer
  (speculative/formhp_penalties), its neighbours' stay as they are.

CPU only, plain pytest."""
from __future__ import annotations

import os
import sys
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_keys_rest_1228 as KT  # noqa: E402
import test_formhp_launch_price_1229 as LP  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_keys_rest_1228 import missed, told  # noqa: E402,F401
from test_formhp_launch_price_1229 import _store, server  # noqa: E402,F401 -- the card's ledger, the scheduler in front of its passes

register_cpu_ci(est_time=25, suite="base-a-test-cpu")


def test_a_pass_whose_keys_have_no_room_ends_its_own_load_first(missed, monkeypatch):  # noqa: F811
    """MUTANTS (the wait left out; the wait behind the release): the load goes on writing into rows and a state that are somebody else's by then, and the next pass takes rows for loaded that have not come."""
    from flliper.srt import runtime_context as RC
    from flliper.srt.managers.schedule_batch import Req
    from flliper.srt.mem_cache import common as MC
    from flliper.srt.mem_cache.base_prefix_cache import MatchPrefixParams
    from flliper.srt.mem_cache.memory_pool import ReqToTokenPool
    from flliper.srt.pdflip import prefill_oom_retreat as back

    rig, fake, lock = missed
    monkeypatch.setattr(RC.get_context(), "_server_args", type("Args", (), {"__getattr__": lambda self, name: False})(), raising=False)      # (every switch off)
    KT.OwnedCard(rig, monkeypatch, lent=0)
    table = rig.tree.req_to_token_pool = ReqToTokenPool(size=4, max_context_len=1028, device="cpu", enable_memory_saver=False)
    r = Req(rid="late", origin_input_text="", origin_input_ids=array("q", fake.origin_input_ids), sampling_params=SamplingParams(max_new_tokens=4))
    rig.sched._add_request_to_queue = lambda req, is_retracted=False: rig.sched.waiting_queue.append(req)
    evictable, seen = rig.tree.evictable_size(), []

    class Load:
        """The end of the load: whoever waits for it finds the pass as it was."""

        def synchronize(self):
            seen.append((rig.tree.evictable_size() < evictable, r.req_pool_idx is not None, r in rig.sched.waiting_queue))

    rig.sched.tree_cache = rig.tree
    monkeypatch.setattr(rig.tree, "cache_controller", types.SimpleNamespace(layer_done_counter=types.SimpleNamespace(events=[None, types.SimpleNamespace(finish_event=Load())])), raising=False)
    adder = types.SimpleNamespace(new_chunked_req=None, new_anchor_tails=None)
    with KT.KR.letting_in(rig.sched):
        lock(r)
        r.prefix_indices = rig.tree.match_prefix(MatchPrefixParams(key=KT.key_of(fake.origin_input_ids[:-1]))).device_indices
        batch = types.SimpleNamespace(maybe_evict_swa=lambda: None, reqs=[r], prefix_lens=[len(r.prefix_indices)], extend_lens=[1], extend_num_tokens=1, device="cpu", tree_cache=rig.tree, req_to_token_pool=table,
                                      hicache_consumer_index=1)
        KT.KR.before_the_pass(rig.sched, adder, [r])
        with pytest.raises(MC.PrefillOutOfPages) as got:
            MC.alloc_for_extend(batch)
        assert not seen and got.value.reason == "keys_at_rest"
        assert back.retreat(rig.sched, got.value, batch, [r], adder) is True
    assert seen == [(True, True, False)], "once, and before anything of the pass is given back"
    assert rig.tree.evictable_size() == evictable and r.req_pool_idx is None and rig.sched.waiting_queue[0] is r


@pytest.mark.parametrize("others", [0, 1, 3])
def test_an_answer_with_penalties_that_comes_a_second_time(server, others):  # noqa: F811
    """MUTANTS (the pass keeps the price it was foreseen with: 1 row, and the lent experts stay beside 3 001; the seat is not written again, or with the prompt's tokens)."""
    from flliper.srt.speculative import formhp_penalties as P

    vocab, srv = 500_000, server()
    pool, seats = P.Pool(5, vocab, "cpu"), [srv.asks(LP.words(900, 20 + i)) for i in range(others)]
    for i, r in enumerate(seats):
        srv.passes()
        r.req_pool_idx, r.kv_committed_len = 2 + i, len(r.origin_input_ids)
        r.sampling_params = SamplingParams(max_new_tokens=9, frequency_penalty=0.2 if i == 0 else 0.0)
    req = srv.asks(LP.words(LP.TEXT))
    req.sampling_params = SamplingParams(max_new_tokens=6000, frequency_penalty=0.3, repetition_penalty=1.1)
    assert srv.passes()[1] == LP.TEXT
    req.req_pool_idx, req.kv_committed_len, batch = 1, LP.TEXT, [req, *seats]
    drawn = torch.arange(len(batch)) + 7
    assert pool.sync(batch, drawn) == len(batch) and int(pool.lens[1]) == int(pool.counts[1].sum()) == 1
    before = [pool.counts[2 + i].clone() for i in range(others)]
    answer = torch.randint(0, 50, (3000,), generator=torch.Generator().manual_seed(1)).tolist()
    req.output_ids, req.retraction_count, req.extend_batch_idx = array("q", answer), 1, 0
    req.prefix_indices, req.extend_range, req.last_node, req.req_pool_idx = torch.empty((0,), dtype=torch.int64), None, None, None
    srv.rests()
    srv.s.waiting_queue.append(req)
    first, rows, free = srv.passes()
    # (what it had said is counted when the pass is foreseen: it is booked once and stands)
    assert 3000 <= first == rows and free >= LP.price(rows) and srv.fit.wider_launches == 0
    req.req_pool_idx, req.kv_committed_len, req.extend_batch_idx = 1, LP.TEXT + 3000, 1
    assert pool.sync(batch, drawn) == 1, "its seat alone is written"
    want = torch.bincount(torch.tensor(answer + [7]), minlength=vocab)
    assert torch.equal(pool.counts[1].long(), want) and int(pool.lens[1]) == 3001
    assert all(torch.equal(pool.counts[2 + i], b) for i, b in enumerate(before))
