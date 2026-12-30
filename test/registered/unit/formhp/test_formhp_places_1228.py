# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PLACES: the scheduler's question whether the next prompt's conversation has a place on the card (formhp_places), and what a start with several of them sets. What the keeper answers is in
test_deepseek_v41_places_1228."""
import inspect
import types

import pytest

from flliper.srt import formhp_places as P


def sched(keeper, waiting=("a", "b"), chunked=None):
    model = types.SimpleNamespace() if keeper is None else types.SimpleNamespace(keeper=keeper)
    return types.SimpleNamespace(waiting_queue=list(waiting), chunked_req=chunked, tp_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(model=model)))


def places(answer, several=True):
    asked = []
    return types.SimpleNamespace(several=several, room=lambda r: (asked.append(r), answer)[1], asked=asked)


def test_the_first_in_the_queue_is_asked_for_and_nobody_else():
    k = places(None)
    assert P.waits(sched(k)) and k.asked == ["a"]
    k = places(0)
    assert not P.waits(sched(k)) and k.asked == ["a"]                           # (place 0 is a place)


@pytest.mark.parametrize("s", [sched(None), sched(places(None, several=False)), sched(places(None), waiting=()), sched(places(None), chunked="a prompt under way"), types.SimpleNamespace(waiting_queue=["a"])],
                         ids=["no such model", "one place only", "nobody waits", "a prompt goes on in its place", "no model"])
def test_everybody_else_is_admitted_as_ever(s):
    assert not P.waits(s)


def test_the_scheduler_asks_before_it_looks_for_prefixes():
    """Behind the count of the running ones, in front of the queue's order and the match of every waiting prompt: a turn in which somebody waits costs the others nothing but the question."""
    from flliper.srt.managers.scheduler import Scheduler

    src = inspect.getsource(Scheduler._get_new_batch_prefill_raw)
    assert src.count("_places.waits(self)") == 1
    assert src.index("gate=batch_full_or_empty_queue(") < src.index("_places.waits(self)") < src.index("self.policy.calc_priority(")


def test_a_prompt_that_has_begun_is_read_to_its_end(monkeypatch):
    """Who asks is told by the model's places alone, a keeper or none; the scheduler's queue admits nobody meanwhile, whatever pass the prompt sits out, and no row of its passes is kept for one who might join."""
    from flliper.srt import formhp_scheduler_hooks as hooks
    from flliper.srt import formhp_short_first as short
    from flliper.srt.managers.scheduler import Scheduler

    model = lambda **kw: types.SimpleNamespace(tp_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(model=types.SimpleNamespace(**kw))), chunked_req="long", _formhp_solo=True)  # noqa: E731
    several = model(fixed=types.SimpleNamespace(talks=2))
    others = [model(fixed=types.SimpleNamespace(talks=1)), model(fixed=None), model(), types.SimpleNamespace(chunked_req="long", _formhp_solo=True)]
    assert P.one_prompt(several) and not any(P.one_prompt(s) for s in others)
    assert short._eligible(several) is None and all(short._eligible(s) == "long" for s in others)
    several._formhp_chunk_fit = object()
    monkeypatch.setattr(hooks, "host_is_detached", lambda: pytest.fail("asked although nobody may join"))
    assert hooks.pass_join_reserve(several, 8192) == 0
    src = inspect.getsource(Scheduler._get_new_batch_prefill_raw)
    loop = src[src.index("for req in self.waiting_queue:\n            if _prompt_under_way:"):]
    assert src.count("_prompt_under_way = self.chunked_req is not None and _places.one_prompt(self)") == 1 and loop.index("continue") < loop.index("adder.add_one_req(")
    assert src.index("_formhp_short_first.short_before_long(self)") < src.index("_places.waits(self)")


def test_what_the_pass_takes_that_reads_the_next_prompt(monkeypatch):
    """Its own rows, or the narrowest pass a long prompt is still read with; and what the card keeps free beside a pass."""
    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_vram_rest as rest

    asked = []
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, sample, mib_per_row=None, fit=None: (asked.append((rows, sample, mib_per_row, fit)), rows << 20)[1])
    monkeypatch.setattr(cf, "NEAR_OOM_MIB", 400), monkeypatch.setattr(rest, "no_second_try_mib", lambda: 128.0)
    fit = types.SimpleNamespace(demand_fit=lambda: "hull", sample="sample", demand_mib_per_row=0.8)
    s = types.SimpleNamespace(_formhp_chunk_fit=fit)
    ask = lambda n, said=0, known=0: P.pass_bytes(s, types.SimpleNamespace(origin_input_ids=[1] * n, output_ids=[2] * said, prefix_indices=[0] * known)) >> 20  # noqa: E731
    assert (ask(700_000), ask(100), ask(100, 5000), ask(5000, 0, 4990)) == (2048 + 272, 100 + 272, 2048 + 272, 10 + 272)
    assert asked[0] == (2048, "sample", 0.8, "hull") and P.pass_bytes(types.SimpleNamespace(), None) == 0


def test_an_answer_that_waits_is_priced_by_the_rows_the_tree_does_not_have(monkeypatch):
    """Nobody has held it against the tree since it left the batch: it is done before the first price. And once more when it gets its place, if something has been computed since."""
    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_vram_rest as rest
    from flliper.srt.managers import schedule_policy

    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, sample, mib_per_row=None, fit=None: rows << 20)
    monkeypatch.setattr(cf, "NEAR_OOM_MIB", 0), monkeypatch.setattr(rest, "no_second_try_mib", lambda: 0.0)
    known, looks = [44_998], []

    def match(tree, r, include_req):
        looks.append(r.rid)
        r.prefix_indices, r.last_node = [0] * known[0], "a node"

    monkeypatch.setattr(schedule_policy, "match_prefix_for_req", match)
    r = types.SimpleNamespace(rid="r", origin_input_ids=[1] * 5000, output_ids=[2] * 40_000, prefix_indices=[], last_node=None)
    s = types.SimpleNamespace(_formhp_chunk_fit=types.SimpleNamespace(demand_fit=lambda: None, sample=None, demand_mib_per_row=None), waiting_queue=[r], chunked_req=None, forward_ct=7, running_batch=None,
                              tree_cache=types.SimpleNamespace(match_prefix=None), get_num_allocatable_reqs=lambda bs: 4)
    ask = lambda **kw: P.pass_bytes(s, r, **kw) >> 20  # noqa: E731
    assert ask() == 2 and looks == ["r"]
    assert ask() == 2 and ask(now=True) == 2 and looks == ["r"]                 # (nothing has happened since)
    s.forward_ct, known[0] = 8, 40_000                                         # (rows have gone out of host RAM meanwhile)
    assert ask() == 2 and looks == ["r"]
    assert ask(now=True) == 2048 and looks == ["r", "r"]


# ---- an answer that waits ------------------------------------------------------------------------------------------------------------------------------
class Batch:
    def __init__(self, reqs):
        self.reqs, self.did = list(reqs), []

    def release_req(self, i, left, args, retain=False):
        self.did.append((self.reqs[i].rid, left, args, retain))

    def filter_batch(self, keep_indices):
        self.reqs = [self.reqs[i] for i in keep_indices]


def req(rid):
    return types.SimpleNamespace(rid=rid, origin_input_ids=[1] * 10, output_ids=[2] * 5)


def test_whoever_waits_is_the_first_in_the_queue_and_a_full_queue_turns_no_answer_away(caplog):
    a, b, c, new = req("a"), req("b"), req("c"), req("new")
    k = types.SimpleNamespace(several=True, pauses=lambda reqs: [b], count={"paused": 0}, room_said=lambda: "3 MiB free")
    s = sched(k, waiting=(new,))
    s.server_args, s.max_queued_requests, seen = "args", 1, []
    s._add_request_to_queue = lambda r, is_retracted: (seen.append((r.rid, is_retracted, s.max_queued_requests)), s.waiting_queue.append(r))
    batch = Batch((a, b, c))
    assert P.pause(s, batch) == 1
    assert batch.did == [("b", 2, "args", True)] and batch.reqs == [a, c] and s.waiting_queue == [b, new]
    assert seen == [("b", True, None)] and s.max_queued_requests == 1 and getattr(b, P.PAUSED) and k.count["paused"] == 1
    P.goes_on(b, k, 15, 14), P.goes_on(b, k, 15, 14), P.goes_on(a, k, 15, 0)
    assert not getattr(b, P.PAUSED)
    lines = [r.getMessage() for r in caplog.records if r.name == P.logger.name]
    assert len(lines) == 2 and "PAUSE rid=b at 15 tokens (5 of them its answer)" in lines[0] and "GOES ON rid=b at 15 tokens after" in lines[1] and all("3 MiB free" in x for x in lines)


@pytest.mark.parametrize("k", [None, types.SimpleNamespace(several=False), types.SimpleNamespace(several=True, pauses=lambda reqs: [])], ids=["no such model", "one place", "there is room"])
def test_nobody_waits_as_long_as_there_is_room(k):
    batch = Batch((req("a"), req("b")))
    assert P.pause(sched(k), batch) == 0 and len(batch.reqs) == 2 and not batch.did


def one_place(room, tokens=100, most=1000):
    """A server of one conversation whose memory grows with it. ``room`` = [bytes in front of what the owner of the card keeps, None = he keeps nothing]; a token takes one, a chunk is ten."""
    t = types.SimpleNamespace(upto=[None], most=most, leaving=0, closed=[], went=[], kept=lambda: 0 if room[0] is None else 2000, there=lambda _t: t.upto[0] or 0, close=lambda *a: t.closed.append(a))
    t.lacks = lambda talk, n: 0 if room[0] is None else max(0, -(-n // 10) * 10 - (t.upto[0] or 0) - room[0])
    t.experts_go = t.went.append
    s = sched(None, waiting=(req("a"),))
    s.waiting_queue[0].origin_input_ids = [1] * tokens
    s.tp_worker.model_runner.model = types.SimpleNamespace(fixed=types.SimpleNamespace(tables=t, talks=1, wide=6), keeper=types.SimpleNamespace(several=False, closed=True), _states={})
    s.sent = []
    s.ipc_channels = types.SimpleNamespace(send_to_tokenizer=types.SimpleNamespace(send_output=lambda out, r: s.sent.append(out)))
    s.running_batch = None
    return s, t


def test_with_one_place_a_prompt_waits_for_memory_only_where_some_is_kept(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(P, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    s, t = one_place([None])
    assert not P.waits(s)                                        # nothing is kept: it is read at once, and its beginning waits, as ever
    room = [50]
    s, t = one_place(room)
    assert P.waits(s) and not t.went
    s.running_batch = types.SimpleNamespace(reqs=["somebody"])
    clock[0] += 60
    assert not P.waits(s) and not s.sent                         # (somebody is served: the scheduler has no place for him anyway)
    s.running_batch = None
    assert P.waits(s)
    clock[0] += 2
    assert P.waits(s) and t.went == [60] and P.waits(s) and t.went == [60]
    room[0] = 80                                                 # (one of them has gone, and the others are on their way: his time begins anew)
    clock[0] += 4
    assert P.waits(s)
    clock[0] += 4
    assert P.waits(s) and not s.sent
    room[0], t.upto[0] = 1, 110                                  # (they went, and the page thread has laid it)
    assert not P.waits(s) and not hasattr(s.waiting_queue[0], P.OUT)


@pytest.mark.parametrize("comes", [True, False], ids=["experts leave", "nobody leaves"])
def test_with_one_place_the_memory_is_asked_for_until_it_comes(monkeypatch, comes):
    """The conversations' own books, and nobody who lays anything for them: 300 000 tokens want 357.5 MiB, 100 are free in front of what is kept. A part is laid, the rest is refused; experts leave some turns later, and the prompt is
    read without anybody's doing. MUTANT (asked for once, when the prompt comes): it waits for ever, and everybody behind it."""
    from test_formhp_talks_1228 import MIB, counted

    from flliper.srt import formhp_vram_rest as rest

    clock, free = [10.0], [1100]
    monkeypatch.setattr(P, "time", types.SimpleNamespace(monotonic=lambda: clock[0])), monkeypatch.setattr(rest, "user_reserve_mib", lambda: 1000.0)
    s, _t = one_place([0], tokens=300_000)
    t = s.tp_worker.model_runner.model.fixed.tables = counted()
    t.driver, t.kept = lambda: free[0] * MIB - t.vf.committed_bytes(), lambda: 1000 * MIB
    turns = []
    for turn in range(14):
        clock[0] += 0.5
        t.tick(s)
        turns.append(P.waits(s))
        assert free[0] * MIB - t.vf.committed_bytes() >= 1000 * MIB                           # (what is kept is not touched in any of them)
        if turn == 5 and comes:
            assert 0 < t.there(0) < 300_000
            free[0] += 400
        if not s.waiting_queue or not turns[-1]:
            break
    if comes:
        assert turns == [True] * 6 + [False] and t.there(0) >= 300_000 and not s.sent
    else:
        assert len(s.sent) == 1 and not s.waiting_queue and t.there(0) == 0


def test_with_one_place_a_prompt_that_does_not_fit_is_refused(monkeypatch):
    from flliper.srt import formhp_vram_rest as rest

    clock = [10.0]
    monkeypatch.setattr(P, "time", types.SimpleNamespace(monotonic=lambda: clock[0])), monkeypatch.setattr(rest, "user_reserve_mib", lambda: 2000.0)
    s, t = one_place([0], tokens=100 << 20, most=1 << 40)
    other = req("b")
    s.waiting_queue.append(other)
    assert P.waits(s)
    t.leaving, clock[0] = 1, 20.0
    assert P.waits(s) and not s.sent                             # (something is on its way back: his time begins behind it)
    t.leaving = 0
    assert P.waits(s) and not s.sent
    clock[0] += 5.0
    assert P.waits(s) and s.waiting_queue == [other] and t.closed == [(0, None, ())]
    why = s.sent[0].finished_reason
    assert why["status_code"] == 503 and "101 MiB are missing beside the 2000 MiB" in why["message"] and "RESERVE_MIB=1899 instead of 2000" in why["message"]


def test_an_answer_alone_ends_a_few_rounds_in_front_of_the_end_of_its_memory(caplog):
    import torch

    s, t = one_place([0])
    r, asked = req("a"), []
    r.req_pool_idx, r.to_finish, r.origin_input_ids = 0, None, [1] * 77

    def full(talk, tokens, beside):
        asked.append((talk, tokens, beside))
        raise torch.OutOfMemoryError("1 byte would take 1 of what the owner of the card keeps free for others")

    t.open, t.upto[0] = full, 100
    batch = Batch((r,))
    assert P.pause(s, batch) == 0 and not asked and r.to_finish is None                       # 82 tokens: three rounds of six are left
    r.output_ids = [2] * 6
    assert P.pause(s, batch) == 0 and asked == [(0, 101, True)] and r.to_finish.to_json() == {"type": "length", "length": 6} and "ENDS rid=a at 83 tokens" in caplog.text
    assert P.pause(s, batch) == 0 and len(asked) == 1            # (he has one round left)


def test_the_scheduler_asks_in_front_of_every_round():
    """Behind the answers that are over, in front of everything that is decided about the rest."""
    from flliper.srt.managers.scheduler import Scheduler

    src = inspect.getsource(Scheduler.update_running_batch)
    assert src.count("_places.pause(self, batch)") == 1
    assert src.index("batch.filter_batch()") < src.index("_places.pause(self, batch)") < src.index("batch.batch_is_full = False") < src.index("self._decode_kv_short(")


@pytest.mark.parametrize("comes,waiting,chunked,waits", [(True, ("a",), None, True), (False, ("a",), None, False), (False, (), None, False), (False, ("a",), "a prompt under way", True)])
def test_for_the_lend_nobody_waits_as_long_as_nobody_can_come(monkeypatch, comes, waiting, chunked, waits):
    """The decode beside one who waits for a place, or for room, keeps its lent rows."""
    from flliper.srt import formhp_scheduler_hooks as H

    said = []
    monkeypatch.setattr(H, "_lend_tick", lambda w, s: said.append(w))
    monkeypatch.setattr(H, "_partner_lend_tick", lambda w, s: said.append(w))
    k = types.SimpleNamespace(several=True, comes=lambda r: comes)
    H.chain_tick_without_executor(sched(k, waiting, chunked))
    assert said == [waits, waits]
    said.clear()
    H.chain_tick_without_executor(sched(None, waiting, chunked))
    assert said == [bool(waiting) or chunked is not None] * 2


def test_a_start_with_several_places_reads_one_prompt_a_pass():
    from flliper.srt.arg_groups.overrides import _deepseek_v41_overrides as says

    hf = types.SimpleNamespace(compress_ratios=[0, 0, 2, 2, 1], kv_source_layer_ids=[2, 4])
    args = lambda **kw: types.SimpleNamespace(**{"disable_radix_cache": False, "page_size": 2, **kw})  # noqa: E731
    assert says(args(max_running_requests=4), hf) == says(args(max_running_requests=2, prefill_max_requests=None), hf) == {"prefill_max_requests": 1}
    assert says(args(max_running_requests=1), hf) == says(args(max_running_requests=4, prefill_max_requests=1), hf) == says(args(), hf) == {}
    assert says(args(max_running_requests=4, page_size=1), hf) == {"page_size": 2, "prefill_max_requests": 1}
    assert says(args(max_running_requests=4, disable_radix_cache=True), hf) == {"prefill_max_requests": 1}
