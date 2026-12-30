# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TWINS (SCHEDULER_RULES R2z on a host without a group): of two requests that read the same new tokens the second waits one pass and takes them from the tree -- only where that pass
really lays a state inside the shared part, and only when both have their first token earlier.

The pair of the tests: 7 434 and 7 224 tokens, both matched to 3 392, one pass of 7 874 rows, 3 776 of them twice, first tokens after 703 and 698 ms.
Where a step lays its states is asked of the REAL step setup (``ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend`` + ``turn_anchor.note_step``, the harness of the rc32 tests), for both models: the 95B alone
(pages of one token, "[INST]"), the Qwen as group D (pages of 64, no turn token, the branch track rides).
Every docstring names the MUTANT that turns the test red."""
from __future__ import annotations

import importlib.util
import inspect
import logging
import os
import pathlib
import random
import sys
from array import array
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

import flliper.srt.managers.schedule_batch as sb  # noqa: E402
from flliper.srt import formhp_detach  # noqa: E402
from flliper.srt import formhp_twins as T  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt import runtime_context as rc  # noqa: E402
from flliper.srt.managers import scheduler as sm  # noqa: E402
from flliper.srt.pdflip import turn_anchor as ta  # noqa: E402
from flliper.srt.utils.common import Range  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

_HERE = pathlib.Path(__file__).resolve().parent


def _load(name, path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


TA0 = _load("_turn_anchor_0929_for_twins", _HERE / "test_pdflip_turn_anchor_0929.py")
INST, END_INST, CHUNK = 3, 4, 64
#: the device's line, Nano 24.12.: 44 ms + 72.8 ms a 1 000 rows
LINE = (44.0, 0.0728)


@pytest.fixture(params=["nano", "nano-alone", "qwen"])          # (alone = behind the peers' detach, as the server runs: there the branching point rides its own track with pages of one token, too)
def model(request, monkeypatch):
    for k in ("FLLIPER_PDFLIP_GROUP", TA0.TOKEN_ENV, "FLLIPER_FORMB_BRANCH_TRACK", "FLLIPER_PDFLIP_D_FORK_ANCHOR", "FLLIPER_FORMB_BRANCH_SLOT", "FLLIPER_PDFLIP_D_TWIN_BRANCH_MIN_TOKENS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv(T.ENV, "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_BIGRAM_ANCHOR_EXACT", "1")
    monkeypatch.setattr(ta, "_INFLIGHT", [])
    monkeypatch.setattr(ta, "d_split_only_rank", lambda: False)
    old = dict(ta._MODEL)
    nano = request.param != "qwen"
    monkeypatch.setattr(formhp_detach, "_HOST_DETACHED", request.param == "nano-alone")
    if nano:
        ta.set_model_token(INST, "inst", "test")
    else:
        monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    page = 1 if nano else CHUNK
    sa = SimpleNamespace(mamba_cache_chunk_size=CHUNK, mamba_checkpoint_interval=None, enable_mamba_extra_buffer=lambda: True, enable_mamba_extra_buffer_lazy=lambda: False, page_size=page,
                         disable_overlap_schedule=False)
    monkeypatch.setattr(sb, "get_server_args", lambda: sa)
    monkeypatch.setattr(rc, "get_server_args", lambda: sa)
    monkeypatch.setattr(vh.BOSS, "pass_line", lambda: LINE, raising=False)
    T.STATS.update(left_out=0, back=0, short=0)
    yield SimpleNamespace(name="nano" if nano else "qwen", page=page, sa=sa, mp=monkeypatch, alone=request.param == "nano-alone")
    ta._MODEL.clear()
    ta._MODEL.update(old)


def prompt(head, last):
    """A shared head and a last message of its own (the way the client builds them): <s> head [INST] last [/INST]."""
    return list(head) + [INST] + list(last) + [END_INST]


def req(rid, ids, prefix, branching=None, **kw):
    r = SimpleNamespace(rid=rid, origin_input_ids=array("q", ids), full_untruncated_fill_ids=array("q", ids), output_ids=[], return_logprob=False, input_embeds=None, session_id=None, multimodal_inputs=None, grammar=None,
                        extra_key=None, prefix_indices=range(prefix), mamba_ping_pong_track_buffer=torch.tensor([0, 1]), mamba_next_track_idx=0, mamba_branching_seqlen=branching, mamba_last_track_seqlen=None,
                        cache_protected_len=prefix, extend_range=None)
    r.__dict__.update(kw)
    return r


def admitted(r):
    r.extend_range = Range(len(r.prefix_indices), len(r.origin_input_ids))
    return r


def laid(m, r, free=(21, 22, 23), tree=None):
    """Where the REAL setup of the request's step lays states: its own track, and every second track that has a slot."""
    batch = SimpleNamespace(req_to_token_pool=SimpleNamespace(get_mamba_ping_pong_other_idx=lambda i: 1 - i, mamba_allocator=TA0._Alloc(list(free))), token_to_kv_pool_allocator=SimpleNamespace(page_size=m.page), reqs=[r])
    batch.tree_cache = tree
    rng = r.extend_range
    entry = sb.ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend(batch, r)
    out = {int(r.mamba_last_track_seqlen)} if entry.track_mask else set()
    ta.note_step(batch=batch, desc=None, req=r, row=0, prefix=rng.start, end=rng.end, track_mask=bool(entry.track_mask), main_track=r.mamba_last_track_seqlen, chunk=CHUNK, page=m.page, tok=ta.armed(m.sa))
    for attr in (ta.PENDING_ATTR, ta.CLOSE_PENDING_ATTR, ta.GEN_PENDING_ATTR, ta.IMAGE_PENDING_ATTR, ta.BRANCH_PENDING_ATTR):
        p = getattr(r, attr, None)
        if p is not None and p[1] is not None:
            out.add(int(p[0]))
    return out


def sched(m, free=4, strict=None):
    al = SimpleNamespace(available_size=lambda: free)
    if strict is not None:
        al._cold_strict = lambda: strict
    return SimpleNamespace(page_size=m.page, tree_cache=SimpleNamespace(page_size=m.page), req_to_token_pool=SimpleNamespace(mamba_allocator=al))


def adder(*reqs):
    return SimpleNamespace(can_run_list=list(reqs))


# ----------------------------------------------------------------------------------------------------------------------------------------- where the states lie
def test_the_states_it_counts_on_are_the_ones_the_real_step_lays(model):
    """400 random steps: every place :func:`states_of` names has a state after the real setup, for both models, with and without a branching point, with and without a free slot.
    A third of the prompts end on the grid, half of the steps know their tree (FORMHP-END-ANCHOR: the end of such a prompt has no key of its own length, the state before it is kept).
    MUTANT: the turn track counted although a branching point took the step's own track over; the step's own track counted although it was taken over; second tracks counted without a slot."""
    rnd, seen, back = random.Random(5), 0, 0
    for _ in range(400):
        prefix = rnd.randrange(0, 40) * CHUNK
        head = [rnd.randrange(100, 900) for _ in range(prefix + rnd.randrange(1, 3000))]
        ids = prompt(head, [7] * rnd.randrange(1, 400))
        if rnd.randrange(3) == 0:
            ids = prompt(head, [7] * (-(len(head) + 2) % CHUNK or CHUNK))
        br = rnd.choice([None, None, prefix, prefix + rnd.randrange(1, 40) * CHUNK, prefix + rnd.randrange(1, 40) * CHUNK + 7])
        free, tree = rnd.choice([(), (21, 22, 23)]), rnd.choice([None, SimpleNamespace(is_eagle=True, bigram_anchor_exact=True, page_size=model.page)])
        r = admitted(req("a", ids, prefix, br))
        want = set(T.states_of(r, model.page, bool(free), tree))
        got = laid(model, r, free, tree)
        assert want <= got, (model.name, prefix, len(ids), br, free, tree, want, got)
        seen += len(want) > 1
        if tree is not None and len(ids) % CHUNK == 0:
            assert len(ids) not in got
            back += 1
    assert back > 30
    assert seen > (60 if model.name == "nano" else 20)          # steps with a second track (the Qwen has the branch's only)


def test_shared_to_finds_the_first_difference():
    """MUTANT: blocks compared, the last one not looked into; a difference in front of ``lo`` not seen."""
    rnd = random.Random(1)
    for _ in range(300):
        n = rnd.randrange(1, 1500)
        a, k = array("q", [rnd.randrange(9) for _ in range(n)]), rnd.randrange(0, n + 1)
        b = array("q", list(a[:k]) + ([a[k] + 1] if k < n else []) + [5] * rnd.randrange(0, 300))
        lo = rnd.randrange(0, n)
        got = T.shared_to(a, b, lo)
        assert got == (k if k > lo else 0), (n, k, lo, got)


# ----------------------------------------------------------------------------------------------------------------------------------------- the rule
def pair(m, shared=7173, own_a=260, own_b=50, prefix=3392, branching=None):
    head = [(i * 7919) % 5000 + 100 for i in range(shared)]
    return admitted(req("a", prompt(head, range(9000, 9000 + own_a)), prefix, branching)), req("b", prompt(head, range(19000, 19000 + own_b)), prefix, branching)


def test_the_users_pair_the_second_waits_one_pass_and_reads_its_own_rest(model, caplog):
    """The Nano's first one lays the state where its last message starts; the Qwen has no such track, there its step is asked for one at the shared end. The waiter is left out once, comes back with the match, and
    is then admitted whatever the tree says. MUTANT: it waits as long as somebody shares with it; the state is not asked for (the Qwen's waiter reads everything again, hf7a 12.11.)."""
    a, b = pair(model)
    s, ad = sched(model), adder(a)
    with caplog.at_level(logging.INFO):
        assert T.left_out(s, ad, b) is True
    assert ad.formhp_twin_pass is True and a.mamba_branching_seqlen == (None if model.name == "nano" else 7168)
    want = getattr(b, T.WAITED)
    assert want == 7168 and want in laid(model, a)
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith(T.MARK))
    # both: 44 + 0.0728 x (4043 + 3833); without the second 44 + 0.0728 x 4043; its own rest of 57 rows 20 ms later
    assert f"rows {len(a.origin_input_ids) - 3392} instead of" in line and "338 and 406 ms behind the launch instead of 617 for both" in line, line
    b.prefix_indices = range(want)
    assert T.left_out(s, adder(a), b) is False and T.left_out(s, adder(a), b) is False
    assert T.STATS == {"left_out": 1, "back": 1, "short": 0}


def test_a_wait_that_gave_nothing_is_named(model, caplog):
    """The state was not there after all (its slot went, the first one was aborted): admitted, and said. MUTANT: silence."""
    a, b = pair(model)
    assert T.left_out(sched(model), adder(a), b)
    with caplog.at_level(logging.WARNING):
        assert T.left_out(sched(model), adder(), b) is False
    assert T.STATS["short"] == 1 and any("NOT THERE" in r.getMessage() for r in caplog.records)


def test_no_state_inside_the_shared_part_no_wait(model):
    """The branching point their match asked for lies below everything: on the Nano it takes the first one's own track over, so its step lays that one state and none at the end of the shared part. It is worth waiting for only
    if the rows down to it pay. MUTANT: K/V alone counts."""
    a, b = pair(model, prefix=1792, branching=1856)
    if model.alone:                         # the branching point rides its own track there: the start of the last message keeps its state, and that is what the second one waits for
        assert laid(model, admitted(pair(model, prefix=1792, branching=1856)[0])) == {1856, 7168, 7424}
        assert T.left_out(sched(model), adder(a), b) is True and getattr(b, T.WAITED) == 7168
        return
    if model.name == "nano":
        assert laid(model, admitted(pair(model, prefix=1792, branching=1856)[0])) == {1856}
        assert T.left_out(sched(model), adder(a), b) is False
    else:                                   # the branch rides there: a second track, the first one has its branching point, no other is planned; 64 rows do not pay for a pass
        assert T.left_out(sched(model), adder(a), b) is False
    a, b = pair(model, prefix=1792, branching=3392)
    assert T.left_out(sched(model), adder(a), b) is True and getattr(b, T.WAITED) == 3392      # 1 600 rows do


def test_both_must_be_earlier(model):
    """600 shared rows cost less than a pass of one's own. No measured line, nobody waits. MUTANT: any shared row is worth it."""
    a, b = pair(model, shared=3392 + 640, own_a=600, own_b=600)
    assert T.left_out(sched(model), adder(a), b) is False
    model.mp.setattr(vh.BOSS, "pass_line", lambda: None, raising=False)
    a, b = pair(model)
    assert T.left_out(sched(model), adder(a), b) is False and not hasattr(b, T.WAITED)
    assert T.earlier(LINE, 4043, 3833, 57) == pytest.approx((617.4, 338.3, 406.5), abs=0.2)
    assert T.earlier(LINE, 4043, 3833, 2950) is not None and T.earlier(LINE, 4043, 3833, 2960) is None      # the edge: 0.0728 x rows saved against 64 ms


@pytest.mark.parametrize("what", ["other head", "other namespace", "read in pieces", "grammar", "first alone", "no slot"])
def test_who_is_admitted_as_ever(model, what):
    """MUTANT: the namespace (a tenant's salt) not compared; a prompt read in pieces waited for although its end is passes away."""
    a, b = pair(model)
    s, ad = sched(model), adder(a)
    if what == "other head":
        b.full_untruncated_fill_ids[3392] += 1
    elif what == "other namespace":
        b.extra_key = "tenant"
    elif what == "read in pieces":
        a.extend_range = Range(3392, 7000)
    elif what == "grammar":
        a.grammar = object()
    elif what == "first alone":
        ad = adder()
    elif what == "no slot":
        s = sched(model, free=0)
    assert T.left_out(s, ad, b) is False and not hasattr(b, T.WAITED) and getattr(ad, "formhp_twin_pass", False) is False
    if what == "no slot":                    # the Form B host after the detach puts the tree's oldest state aside
        assert T.left_out(sched(model, free=0, strict=True), ad, b) is True


def test_an_error_admits(model):
    """MUTANT: it raises into the scheduler's loop."""
    a, b = pair(model)
    assert T.left_out(SimpleNamespace(page_size=1, req_to_token_pool=None), adder(SimpleNamespace(extend_range=Range(3392, 7000))), b) is False


# ----------------------------------------------------------------------------------------------------------------------------------------- the scheduler
@pytest.mark.parametrize("group, said, want", [(None, None, True), (None, "auto", True), (None, "0", False), (None, "1", True), ("D", None, False), ("D", "auto", False), ("D", "1", True), ("P", None, False)])
def test_on_where_the_start_names_no_group_and_a_switch_of_the_live_file(monkeypatch, group, said, want):
    """R2z holds on every host; group D has a rule of its own for the same two requests (``pdflip/d_twin_pass``). MUTANT: on beside it; off where nothing is said."""
    from flliper.srt import formhp_pf2b_switches as sw

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    for k, v in (("FLLIPER_PDFLIP_GROUP", group), (T.ENV, said)):
        monkeypatch.delenv(k, raising=False)
        if v is not None:
            monkeypatch.setenv(k, v)
    assert T.on() is want and T.ENV in sw.NAMES
    monkeypatch.setenv("FLLIPER_FORMHP", "0")
    assert T.on() is (said == "1"), "outside Form B only when somebody says so"


def test_the_result_of_the_first_ones_pass_is_taken_at_once():
    """MUTANT: an iteration later, the waiter was looked at before the tokens were in the tree (24.12.)."""
    res = SimpleNamespace(delay_sample_func=None)
    assert T.result_now(SimpleNamespace(formhp_twin_pass=True), res) is True
    for batch, r in ((SimpleNamespace(formhp_twin_pass=False), res), (SimpleNamespace(), res), (None, res), (SimpleNamespace(formhp_twin_pass=True), None),
                     (SimpleNamespace(formhp_twin_pass=True), SimpleNamespace(delay_sample_func=print))):
        assert T.result_now(batch, r) is False


def test_where_it_stands_in_the_scheduler():
    """The question is asked of a matched request, in front of the adder; the others behind it go on; no room is held back for it; the pass is marked. MUTANT: one of these lines gone."""
    raw = inspect.getsource(sm.Scheduler._get_new_batch_prefill_raw)
    match, ask, add = raw.index("req.init_next_round_input(self.tree_cache)"), raw.index("_twins_on and _formhp_twins.left_out(self, adder, req)"), raw.index("res = adder.add_one_req(")
    assert match < ask < add and "_twins_on = self._formhp_solo is True and _formhp_twins.on()" in raw
    held = raw.index('_note_skip("formhp_twin", req.rid)')
    assert add < held < raw.index("break", held) and raw[held:].split("\n")[1].strip() == "continue"
    assert '_d_admit_refusal.stamp(adder, req, "formhp_twin", res)' in raw               # what the hook reads: no room is held for it (the test below)
    assert 'new_batch.formhp_twin_pass = getattr(adder, "formhp_twin_pass", False) is True' in raw
    assert "or _formhp_twins.result_now(batch, batch_result)\n" in inspect.getsource(sm.Scheduler.event_loop_overlap)


@pytest.mark.parametrize("gate, held", [("formhp_twin", False), ("pf2b_episode", False), ("lifetime", True)])
def test_no_room_is_held_for_the_one_that_waits_a_pass(monkeypatch, gate, held):
    """The real hook of the refused branch: a request refused for room lends no chunk room until the state changes; one that waits a pass for its twin was refused nothing. MUTANT: the twin's gate not known to the hook."""
    from flliper.srt import formhp_room_gate as RG
    from flliper.srt import formhp_scheduler_hooks as hooks
    from flliper.srt.managers.schedule_policy import AddReqResult
    from flliper.srt.pdflip import d_admit_refusal

    seen = []
    monkeypatch.setattr(RG, "note_refused", lambda sched, req, res, adder=None: seen.append(req.rid))
    adder, req = SimpleNamespace(can_run_list=[]), SimpleNamespace(rid="second")
    d_admit_refusal.stamp(adder, req, gate, AddReqResult.OTHER)
    hooks.note_admit_refused(SimpleNamespace(waiting_queue=[], running_batch=SimpleNamespace(reqs=[])), req, AddReqResult.OTHER, adder=adder)
    assert seen == (["second"] if held else [])
