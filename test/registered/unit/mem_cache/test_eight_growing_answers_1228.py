# SPDX-License-Identifier: Apache-2.0
"""Eight answers grow in a pool that cannot hold them: what gives way, and in which order (qwen-1228). CPU only.

The K/V of Qwen3.8-Flash-Next has 2 097 152 places, a conversation may take half of them. When the answers have filled the pool: a resting conversation leaves it first, then what is lent grows back (the stage of the K/V, by the
relief of the extend), and only then an answer that is being written is put back, the youngest. It waits at the head of the queue, its rows stay in the tree for as long as nobody needs them, and it goes on where it was when
it fits again. Nobody sees an error, nobody waits for ever, and two answers do not push each other out by turns: who comes back needs room for what he is going to write, not for the next token alone.

Real here: ``Scheduler.update_running_batch`` with its decision, the relief and the way back into the queue; ``ScheduleBatch`` with the drafter's rounds (reservation, filter, merge, retraction); the gate for those who were put
back (pdflip.d_park_runtime, d_seats); the ``PrefillAdder``; the prefix tree with its recurrent states, and the paged allocator with 64 tokens a page. The model is a number of tokens a round, a round's results come one round
later, and every row knows which token was written into it: whoever reads a row reads the text it holds."""
from __future__ import annotations

import os
import random
import sys
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "formhp")]

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_detach  # noqa: E402
from flliper.srt.managers import scheduler as sm  # noqa: E402
from flliper.srt.managers import schedule_policy as sp  # noqa: E402
from flliper.srt.managers.schedule_batch import FINISH_LENGTH, Req, ScheduleBatch  # noqa: E402
from flliper.srt.managers.schedule_policy import AddReqResult, PrefillAdder  # noqa: E402
from flliper.srt.mem_cache import common as C  # noqa: E402
from flliper.srt.mem_cache.common import get_alloc_reserve_per_decode, maybe_cache_unfinished_req, release_kv_cache  # noqa: E402
from flliper.srt.pdflip import d_park_runtime, d_seats  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.srt.server_args import get_global_server_args  # noqa: E402
from flliper.srt.speculative.dflash_info_v2 import DFlashDraftInputV2  # noqa: E402
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402
from flliper.test.triton_interpret import interpreted_kernels  # noqa: E402

from test_formhp_state_under_its_text_1225 import GRID, Server  # noqa: E402

P, W, SEATS = 64, 8, 8
OWN = ("update_running_batch", "_decode_kv_short", "_kvret1_evict_reread", "_refresh_uniform_min_avail_local", "_formhp_decode_relief", "uniform_min_avail", "_publish_rank_alone_evict_floor",
       "_publish_uniform_evict_floor", "_retract_decode_and_requeue", "_969ad_note_retract", "_pdflip_d_park_draft_snapshot", "_pdflip_d_park_draft_save", "_pdflip_d_park_note_retracted",
       "_pdflip_d_park_admission", "_pdflip_note_head_refusal", "_uniform_avail_is_local")


class Desk:
    """The scheduler's side of a pool of so many pages: its own functions decide, the model is a number of tokens a round."""

    def __init__(self, monkeypatch, pages, clip=None, parks=True):
        monkeypatch.setattr(formhp_detach, "_HOST_DETACHED", True)
        monkeypatch.setattr(C, "_extend_relief_providers", [])
        if clip is not None:
            monkeypatch.setattr(sp, "CLIP_MAX_NEW_TOKENS", clip)
        s = self.s = Server(monkeypatch, P)
        if not parks:                                                                    # (the start of the other models of Form B: who goes back is no parked request, his rows are given up)
            monkeypatch.delenv("FLLIPER_PDFLIP_GROUP")
        a = get_global_server_args()
        a.speculative_algorithm, a.speculative_num_draft_tokens, a.speculative_num_steps, a.speculative_eagle_topk, a.max_running_requests, a.pp_size = "DFLASH", W, 1, 1, SEATS, 2
        self.away = s.alloc.alloc(s.alloc.available_size() - pages * P)                  # (the pool is as small as the test says)
        self.pages, self.text, self.words, self.n = pages, {}, torch.zeros(s.alloc.size + P, dtype=torch.long), 0
        self.log, self.aborted, self.retracted, self.unfair, self.passes, self.reread = [], [], {}, [], 0, 0
        self.running, self.inflight, self.done = ScheduleBatch(reqs=[], batch_is_full=False), [], []
        q = self.sched = types.SimpleNamespace(
            server_args=a, tree_cache=s.tree, token_to_kv_pool_allocator=s.alloc, req_to_token_pool=s.pool, kv_session_offload=None, tp_cpu_group=None, waiting_queue=[], chunked_req=None, forward_ct=0,
            admission_limiter=types.SimpleNamespace(auto=False, current=SEATS), new_token_ratio_tracker=sm.NewTokenRatioTracker.from_server_args(a), _cross_schedule_mode=False, _formhp_solo=True,
            metrics_reporter=types.SimpleNamespace(num_retracted_reqs=0, enable_metrics=False), is_mixed_chunk=False, ps=types.SimpleNamespace(tp_size=1, pp_size=1, tp_rank=0),
            ipc_channels=types.SimpleNamespace(send_to_tokenizer=types.SimpleNamespace(send_output=lambda out, req=None: self.aborted.append(out.rid))), _formhp_mem_sched=None)
        q._KVRET1_LOG_FIRST, q._KVRET1_LOG_EVERY = sm.Scheduler._KVRET1_LOG_FIRST, sm.Scheduler._KVRET1_LOG_EVERY
        for name in OWN:
            setattr(q, name, types.MethodType(getattr(sm.Scheduler, name), q))
        q._add_request_to_queue = self._again

    # -- the requests
    def ask(self, prompt, answer):
        """Somebody asks: a prompt of so many tokens, an answer of so many."""
        k, self.n = self.n, self.n + 1
        text = self.s.words(prompt + answer)
        r = Req(rid=f"r{k}", origin_input_text="", origin_input_ids=array("q", text[:prompt]), sampling_params=SamplingParams(temperature=0, max_new_tokens=answer))
        r.output_ids, r.swa_uuid_for_lock, r.extra_key, r.kv_arrival_seq = array("q"), None, None, k
        self.text[r.rid] = text
        self.sched.waiting_queue.append(r)
        return r

    def _again(self, req, is_retracted=False):
        assert is_retracted
        young = [r.rid for r in self.running.reqs if r is not req and not r.finished() and r.kv_arrival_seq > req.kv_arrival_seq]
        self.unfair += [(self.passes, req.rid, young)] if young else []
        self.retracted[req.rid] = self.retracted.get(req.rid, 0) + 1
        self.log.append((self.passes, "back", req.rid, len(req.output_ids)))
        self.sched.waiting_queue.append(req)

    # -- a round
    def publish(self):
        q = self.sched
        q._uniform_min_avail = int(self.s.alloc.available_size())
        q._publish_rank_alone_evict_floor(q._uniform_min_avail)

    def admit(self):
        """The admission as far as it decides over the pool: the gate for those who were put back, the adder's budget."""
        q, s = self.sched, self.s
        if not q.waiting_queue or len(self.running.reqs) >= SEATS:
            return []
        gate = q._pdflip_d_park_admission(self.running)
        adder = PrefillAdder(P, s.tree, s.alloc, self.running, q.new_token_ratio_tracker.current, 1 << 20, 1 << 20, 0, 0, max_running_requests=SEATS, waiting_queue_len=len(q.waiting_queue))
        for r in list(q.waiting_queue):
            if len(self.running.reqs) + len(adder.can_run_list) >= SEATS:
                break
            if gate is not None and gate.skip(r, admitted=[x.rid for x in adder.can_run_list]) is not None:
                continue
            r.init_next_round_input(s.tree)
            r.cache_protected_len = len(r.prefix_indices)
            res = adder.add_one_req(r, truncation_align_size=None)
            if res != AddReqResult.CONTINUE and not (adder.can_run_list and adder.can_run_list[-1] is r):
                d_park_runtime.note_head_refusal(q, r, adder)
                if res == AddReqResult.NO_TOKEN and getattr(q, "_pdflip_sa_no_token", None) is None:
                    q._pdflip_sa_no_token = str(r.rid)
                    d_park_runtime.note_adder_refusal(q, adder, r, self.running)
                r.mamba_cow_src_index, r.mamba_needs_clear = None, False
                if res == AddReqResult.NO_TOKEN:
                    break
            elif res != AddReqResult.CONTINUE:
                break
        got = list(adder.can_run_list)
        q.waiting_queue = [r for r in q.waiting_queue if not any(r is g for g in got)]
        return got

    def read(self, reqs):
        """A pass: the new part of every prompt (and of an answer that was put back) is read, one token comes out."""
        s = self.s
        for r in reqs:
            src, found, text = getattr(r, "mamba_cow_src_index", None), len(r.prefix_indices), self.text[r.rid]
            had = s.read[int(src.reshape(-1)[0])] if src is not None else 0
            assert had == found, f"{r.rid}: the state has read {had} tokens, the rows in front of the pass are {found}"
            assert found == 0 or torch.equal(self.words[r.prefix_indices.long()], torch.tensor(text[:found])), f"{r.rid}: the tree gave rows of another text"
            if r.output_ids:
                self.log.append((self.passes, "again", r.rid, len(r.output_ids), found))
                self.reread += len(r.origin_input_ids) + len(r.output_ids) - found
        b = ScheduleBatch.init_new(reqs, s.pool, s.alloc, s.tree, s.model, True, SpeculativeAlgorithm.DFLASH)
        b.prepare_for_extend()
        for i, r in enumerate(reqs):
            begin, end = len(r.prefix_indices), len(r.origin_input_ids) + len(r.output_ids)
            if b.mamba_track_mask is not None and bool(b.mamba_track_mask[i]):
                n = int(b.mamba_track_seqlens[i]) - begin
                s.read[int(b.mamba_track_indices[i])] = end if n % GRID == 0 else begin + n // GRID * GRID
            self.words[s.pool.req_to_token[r.req_pool_idx, begin:end].long()] = torch.tensor(self.text[r.rid][begin:end])
            r.output_ids.append(self.text[r.rid][end])
            maybe_cache_unfinished_req(r, s.tree)
            self._ended(r)
        n = len(reqs)
        b.spec_info = DFlashDraftInputV2(topk_p=torch.empty((n, 0)), topk_index=torch.empty((n, 0), dtype=torch.int64), bonus_tokens=torch.zeros(n, dtype=torch.int64), new_seq_lens=torch.zeros(n, dtype=torch.int64),
                                         hidden_states=torch.empty((n, 0)))
        b.spec_info.nxt_kv_lens_cpu = torch.tensor([r.kv_allocated_len for r in reqs], dtype=torch.int32)
        b.spec_info.nxt_kv_lens_sum = int(b.spec_info.nxt_kv_lens_cpu.sum())
        return b

    def _ended(self, r):
        if len(r.output_ids) >= r.sampling_params.max_new_tokens:
            r.finished_reason = FINISH_LENGTH(length=len(r.output_ids))
            assert list(r.output_ids) == self.text[r.rid][len(r.origin_input_ids):], f"{r.rid}: another answer"
            release_kv_cache(r, self.s.tree)
            self.done.append(r.rid)
            self.log.append((self.passes, "done", r.rid, len(r.output_ids)))

    def launch(self, b, taken):
        """A round: every request's block is written behind its last token, so many of the drafts stand. The results come one round later."""
        out, table, reserve = [], self.s.pool.req_to_token, get_alloc_reserve_per_decode(alloc_len=W)
        for r in b.reqs:
            late = sum(n for q_, n in self.inflight if q_ is r)
            text, at = self.text[r.rid], r.kv_committed_len + late
            assert at + W <= r.kv_allocated_len, f"{r.rid}: a round writes {at}..{at + W}, it has {r.kv_allocated_len} places (reserve {reserve})"
            rows = table[r.req_pool_idx, :at].long()
            assert torch.equal(self.words[rows], torch.tensor(text[:at])), f"{r.rid}: a row holds another text"
            n = min(taken(r), len(text) - at)
            block = torch.full((W,), -1, dtype=torch.long)
            block[:n] = torch.tensor(text[at:at + n], dtype=torch.long)
            self.words[table[r.req_pool_idx, at:at + W].long()] = block
            out.append((r, n))
        return out

    def land(self, results):
        for r, n in results:
            if r.finished() or r.is_retracted:
                continue
            at = len(r.origin_input_ids) + len(r.output_ids)
            r.output_ids.extend(self.text[r.rid][at:at + n][:r.sampling_params.max_new_tokens - len(r.output_ids)])
            r.kv_committed_len = min(r.kv_committed_len + n, len(r.origin_input_ids) + len(r.output_ids))
            self._ended(r)

    def round(self, taken=lambda r: 5):
        """One turn of the loop. -> who ran"""
        self.passes += 1
        self.running.filter_batch()
        self.publish()
        got = self.admit()
        if got:
            self.land(self.inflight)
            self.inflight = []
            b = self.read(got)
            self.running.filter_batch()
            b.filter_batch()
            if not self.running.is_empty() and not b.is_empty():
                self.running.merge_batch(b)
            elif not b.is_empty():
                self.running = b
            return [r.rid for r in got]
        if self.running.is_empty():
            self.land(self.inflight)
            self.inflight = []
            return []
        with interpreted_kernels():
            b = self.running = self.sched.update_running_batch(self.running)
        now = [] if b.is_empty() else self.launch(b, taken)
        self.land(self.inflight)
        self.inflight = now
        return [r.rid for r in b.reqs]

    def until_all_are_through(self, taken=lambda r: 5, rounds=4000, comes=None):
        still = 0
        while len(self.done) < self.n or comes:
            if comes and comes[0][0] <= self.passes:
                self.ask(*comes.pop(0)[1:])
            ran = self.round(taken)
            still = 0 if ran or not self.n > len(self.done) else still + 1
            assert still < 25, ("nobody runs", self.passes, [(r.rid, len(r.output_ids)) for r in self.sched.waiting_queue], self.s.alloc.available_size() // P, self.log[-20:])
            assert self.passes < rounds, ("no end", self.log[-40:])
        assert not self.aborted and sorted(self.done) == sorted(self.text)


MODELS = pytest.mark.parametrize("parks", [True, False], ids=["Qwen3.8-Flash-Next (group D)", "the other models of Form B"])


@MODELS
def test_eight_answers_where_four_fit(monkeypatch, parks):
    d = Desk(monkeypatch, pages=40, clip=16, parks=parks)
    for _ in range(8):
        d.ask(100, 500)
    d.until_all_are_through()
    back = [x[2] for x in d.log if x[1] == "back"]
    assert back[:4] == ["r7", "r6", "r5", "r4"] and not d.unfair, d.log                          # the youngest first, one after the other as the rest grows
    if parks:
        assert len(back) == 4 and [x[2] for x in d.log if x[1] == "again"] == ["r4", "r5", "r6", "r7"], d.log      # ... and back in the order in which they had asked


def test_a_conversation_at_rest_goes_before_anybody_is_put_back(monkeypatch):
    d = Desk(monkeypatch, pages=40, clip=16)
    d.ask(600, 5)
    d.until_all_are_through()
    rests = d.s.tree.evictable_size()
    for _ in range(3):
        d.ask(100, 500)
    d.until_all_are_through()
    assert rests >= 9 * P and not d.retracted, (rests, d.log)
    assert d.s.tree.evictable_size() <= 1800


@pytest.mark.parametrize("lent,put_back", [(10, 0), (3, 1), (0, 2)], ids=["enough", "too little", "nothing"])
def test_what_is_lent_comes_back_before_anybody_is_put_back(monkeypatch, lent, put_back):
    """The relief of the K/V's stage: experts give their rows up, the pool is larger from then on."""
    d = Desk(monkeypatch, pages=18, clip=16)
    d.sched._formhp_mem_sched, asked = object(), []

    def relief(tokens):
        asked.append(tokens)
        n = min(lent - len(given), -(-tokens // P))
        given.extend(range(n))
        back, d.away = d.away[: n * P], d.away[n * P:]
        if n:
            d.s.alloc.free(back)
        return n * P

    given = []
    monkeypatch.setattr(C, "_extend_relief_providers", [relief])
    for _ in range(4):
        d.ask(100, 300)
    d.until_all_are_through()
    assert asked and len(given) == lent if lent < 10 else len(given) <= lent
    assert len(d.retracted) == put_back, d.log


@MODELS
def test_the_youngest_goes_back_wherever_it_stands_in_the_batch(monkeypatch, parks):
    """The first of them asked with a prompt that took long to read: it was the last to write, and stood at the back."""
    d = Desk(monkeypatch, pages=40, clip=16, parks=parks)
    late = d.ask(300, 400)
    d.sched.waiting_queue.clear()
    for _ in range(7):
        d.ask(100, 500)
    d.round()
    d.sched.waiting_queue.append(late)
    d.round()
    assert [r.rid for r in d.running.reqs] == [f"r{k}" for k in (1, 2, 3, 4, 5, 6, 7, 0)]
    while not d.retracted:
        d.round()
    assert [r.rid for r in d.running.reqs] == [f"r{k}" for k in (1, 2, 3, 4, 5, 6, 7, 0) if f"r{k}" not in d.retracted], "the others stand where they stood"
    d.until_all_are_through()
    assert not d.unfair and "r0" not in d.retracted, d.log


@pytest.mark.parametrize("group", ["D", "P", None])
@pytest.mark.parametrize("detached", [True, False], ids=["Form B", "the 27B"])
def test_where_a_drafters_batch_can_lose_its_last_row_alone_nothing_changes(monkeypatch, detached, group):
    """The 27B's groups are no Form B host: there the order is the one it was, whoever is the youngest."""
    monkeypatch.setattr(formhp_detach, "_HOST_DETACHED", detached)
    monkeypatch.delenv("FLLIPER_PDFLIP_GROUP", raising=False)
    if group is not None:
        monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", group)
    old, young, middle = (types.SimpleNamespace(rid=f"x{k}", kv_arrival_seq=k, priority=None, output_ids=[], origin_input_ids=[]) for k in (0, 2, 1))
    a = types.SimpleNamespace(retraction_policy="length", schedule_low_priority_values_first=False)
    got = ScheduleBatch._get_decode_retraction_order([young, middle, old], a, allow_policy_sort=False)
    assert got == ([2, 1, 0] if detached else [0, 1, 2]), "(whoever stands last here goes first)"


@pytest.mark.parametrize("clip", [16, 64, 4096])
@pytest.mark.parametrize("seed", [1, 3])
def test_whoever_comes_and_however_much_they_write(monkeypatch, seed, clip):
    """Answers of any length at any speed, more of them come meanwhile."""
    rnd = random.Random(seed)
    d = Desk(monkeypatch, pages=rnd.randint(18, 48), clip=clip)
    for _ in range(8):
        d.ask(rnd.randint(20, 300), rnd.randint(100, 640))
    d.until_all_are_through(lambda r: rnd.randint(1, 8), comes=sorted((rnd.randint(1, 260), rnd.randint(20, 400), rnd.randint(50, 500)) for _ in range(6)))
    assert not d.unfair, d.unfair
    for rid, n in d.retracted.items():
        at = [(x[0], x[3]) for x in d.log if x[1] == "back" and x[2] == rid]
        ends = [x[0] for x in d.log if x[1] == "done"]
        for (r0, _w0), (r1, _w1) in zip(at, at[1:]):
            assert any(r0 < e <= r1 for e in ends) or r1 - r0 >= clip // 8, (rid, at, "put back again, and nobody had got anything of it")
