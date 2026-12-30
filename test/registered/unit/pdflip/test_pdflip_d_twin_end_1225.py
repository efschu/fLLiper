# SPDX-License-Identifier: Apache-2.0
"""PDFLIP-D-TWIN-PASS at the END of the first one's prompt: whoever waited for its twin goes on from a state that has read exactly the tokens in front of him.

Two requests with the same text, or one that goes on where the other ends: the only state of the first one's pass that serves the second lies at its prompt's end. A prompt of n x 64 tokens is the case to look at. The
tree is keyed by pairs of tokens there, behind the last one no pair is known yet, and a state filed one page short of what it has read makes the second one read 64 tokens twice (FORMHP-END-ANCHOR). Without the rule he
computes everything himself and is right; so the rule must not hand him such a state.

Every case runs for both kinds of host: group D with pages of 64 tokens (ZR-4 for two in one plan), and a start that names no group, with pages of one token (``formhp_twins`` for two in one plan). Who comes while
the first one's pass is on the card is ``running_first``'s on both.

Real are the rule (both cases), the plan of the tracks (``ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend``, ``turn_anchor.note_step``), the backend's choice of the state a track takes
(``_init_track_ssm_indices``), the pools and the hybrid tree with pair keys. The card is a stand-in: a state is the list of the tokens it has read."""
from __future__ import annotations

import os
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_detach
from flliper.srt import formhp_twins as T
from flliper.srt import formhp_vram_haus as vh
from flliper.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from flliper.srt.environ import envs
from flliper.srt.managers import schedule_batch as sb
from flliper.srt.managers.schedule_batch import Range, Req
from flliper.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator, TokenToKVPoolAllocator
from flliper.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from flliper.srt.mem_cache.cache_init_params import CacheInitParams
from flliper.srt.mem_cache.memory_pool import HybridLinearKVPool, HybridReqToTokenPool
from flliper.srt.mem_cache.radix_cache import RadixKey
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from flliper.srt.pdflip import d_twin_pass as tw
from flliper.srt.pdflip import turn_anchor as ta
from flliper.srt.sampling.sampling_params import SamplingParams
from flliper.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

PAGE, STATE = 64, ComponentType.MAMBA
#: the token a message starts with
TURN = 7
GRID = 33 * PAGE                                                                # 2 112 tokens: more than the rule asks for (``RUNNING_MIN``)
LINEAR, FULL = [0, 1, 2], (3,)


class Card:
    """The pools, the tree, and what every state slot has read."""

    def __init__(self, page=None):
        self.page = page = page or HOST["page"]
        sa = ServerArgs(model_path="dummy", page_size=page)
        sa._mamba_cache_chunk_size, sa.chunked_prefill_size, sa.max_running_requests = PAGE, 16384, 4
        sa.mamba_radix_cache_strategy = "extra_buffer"
        set_global_server_args_for_scheduler(sa)
        with envs.FLLIPER_MAMBA_SSM_DTYPE.override("bfloat16"):
            shape = Mamba2StateShape.create(tp_world_size=1, intermediate_size=64, n_groups=1, num_heads=1, head_dim=4, state_size=4, conv_kernel=4)
            cp = Mamba2CacheParams(shape=shape, layers=LINEAR)
        self.pool = HybridReqToTokenPool(size=6, mamba_size=40, mamba_spec_state_size=6, max_context_len=8192, device="cpu", enable_memory_saver=False, cache_params=cp, mamba_layer_ids=LINEAR,
                                         enable_mamba_extra_buffer=True, speculative_num_draft_tokens=3)
        size = 256 * PAGE
        kv = HybridLinearKVPool(size=size, dtype=torch.bfloat16, page_size=page, head_num=1, head_dim=2, full_attention_layer_ids=list(FULL), device="cpu", enable_memory_saver=False,
                                mamba_pool=self.pool.mamba_pool)
        kw = dict(size=size, dtype=torch.bfloat16, device="cpu", kvcache=kv, need_sort=False)
        self.kv = PagedTokenToKVPoolAllocator(page_size=page, **kw) if page > 1 else TokenToKVPoolAllocator(**kw)
        self.tree = UnifiedRadixCache(params=CacheInitParams(
            req_to_token_pool=self.pool, token_to_kv_pool_allocator=self.kv, page_size=page, disable=False, sliding_window_size=None, tree_components=(ComponentType.FULL, STATE),
            enable_mamba_extra_buffer=True, enable_kv_cache_events=False, eviction_policy="lru", is_eagle=True))
        self.read = {}                                                          # state slot -> the tokens it has read

    def comes(self, rid, ids):
        r = Req(rid=rid, origin_input_text="", origin_input_ids=array("q", ids), sampling_params=SamplingParams(temperature=0, max_new_tokens=1))
        r.output_ids = array("q")
        r.full_untruncated_fill_ids, r.extra_key, r.swa_uuid_for_lock = array("q", ids), None, None
        self.looks(r)
        return r

    def looks(self, r):
        """The match of the admission: all but the last token (somebody has to compute the next one's logits). -> how deep"""
        got = self.tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", r.origin_input_ids[:-1]), is_bigram=True)))
        r.prefix_indices, r.last_node = got.device_indices.to(torch.int64), got.last_device_node
        r.cache_protected_len = len(r.prefix_indices)
        slot = r.last_node.component_data[STATE].value if r.cache_protected_len else None
        r.starts_from = () if slot is None else self.read[int(slot)]
        return len(r.prefix_indices)

    def step(self, r):
        """The rest of its prompt in one pass: planned as the scheduler plans it, on the card, its result in the tree."""
        start, end = len(r.prefix_indices), len(r.origin_input_ids)
        self.tree.inc_lock_ref(r.last_node)
        assert self.pool.alloc([r]) is not None
        self.pool.write((r.req_pool_idx, slice(0, start)), r.prefix_indices)
        rows = -(-(end - start) // self.page) * self.page
        self.pool.write((r.req_pool_idx, slice(start, end)), self.kv.alloc(rows)[: end - start])
        r.set_extend_range(start, end)
        r.kv_allocated_len = r.kv_committed_len = end
        batch = types.SimpleNamespace(reqs=[r], req_to_token_pool=self.pool, token_to_kv_pool_allocator=self.kv, tree_cache=self.tree)
        track = sb.ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend(batch, r)
        desc = ta.note_step(batch=batch, desc=None, req=r, row=0, prefix=start, end=end, track_mask=bool(track.track_mask), main_track=r.mamba_last_track_seqlen, chunk=PAGE, page=self.page, tok=ta.armed())
        self.batch, r.on_card = batch, (track, desc, start, end)

    def through(self, r):
        track, desc, start, end = r.on_card
        ids, before = tuple(r.origin_input_ids), tuple(r.starts_from)
        after = lambda n: before + ids[start: start + n]                        # noqa: E731 -- the state behind n rows of this pass
        if track.track_mask:
            h, h_dst, last, last_dst = _taken(track, start, end)
            for row, dst in zip(h, h_dst):
                self.read[dst] = after(row * PAGE)                              # (the chunk rule keeps the state in front of every 64th row)
            for dst in last_dst:
                self.read[dst] = after(end - start)
        self.read[int(r.mamba_pool_idx)] = after(end - start)
        for a in ta._ATTR_KIND:
            p = getattr(r, a, None)
            if isinstance(p, tuple) and p[1] is not None:
                self.read[int(p[1])] = after(int(p[0]) - start)
        if desc is not None:
            desc.done.update(desc.need)
        self.tree.cache_unfinished_req(r)


def _taken(track, start, end):
    """Which state the tracked slot gets, by the backend's own rule: (rows in front of an inner state, its slot, the last state's rows, its slot)."""
    from flliper.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

    be = object.__new__(GDNAttnBackend)
    be.device = torch.device("cpu")
    one = lambda x, dtype=torch.int64: torch.tensor([x], dtype=dtype)           # noqa: E731
    fb = types.SimpleNamespace(mamba_track_mask=one(True, torch.bool), extend_seq_lens=one(end - start), mamba_track_indices=one(int(track.track_index)), mamba_track_seqlens=one(int(track.track_seqlen)),
                               extend_prefix_lens=one(start), mamba_track_mask_cpu=[True], mamba_track_seqlens_cpu=[int(track.track_seqlen)], extend_prefix_lens_cpu=[start], extend_seq_lens_cpu=[end - start])
    return [t.tolist() for t in be._init_track_ssm_indices(torch.tensor([99]), fb)]


#: what the test at hand runs on
HOST = {"group": "D", "page": PAGE}


@pytest.fixture(autouse=True, params=[("D", PAGE), ("", 1)], ids=["group-D-pages-of-64", "no-group-pages-of-1"])
def _form_b(request, monkeypatch):
    """Form B as it ships: the second tracks' positions without a turn token, pair keys with the exact length, the host behind its partner cards' detach."""
    from flliper.srt.formhp_chunk_fit import uncached_rows  # noqa: F401  (the rule asks it for the newcomer's match)

    monkeypatch.setitem(HOST, "group", request.param[0])
    monkeypatch.setitem(HOST, "page", request.param[1])
    for k in (tw.ENV, tw.ENV_MIN_TOKENS, tw.ENV_BRANCH, tw.ENV_BRANCH_MIN, tw.ENV_RUNNING, T.ENV, "FLLIPER_PDFLIP_GROUP", "FLLIPER_PDFLIP_TURN_ANCHOR_TOKEN", "FLLIPER_PDFLIP_FORK_ANCHOR_TOKEN",
              "FLLIPER_FORMB_BRANCH_TRACK", ta.BRANCH_SMALL_PAGE_ENV):
        monkeypatch.delenv(k, raising=False)
    if HOST["group"]:
        monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", HOST["group"])
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_BIGRAM_ANCHOR_EXACT", "1")
    monkeypatch.setattr(ta, "_INFLIGHT", [])
    monkeypatch.setattr(ta, "d_split_only_rank", lambda: False)
    monkeypatch.setattr(tw, "AFTER", {"first": 0, "taken": 0, "missed": 0, "tokens": 0})
    monkeypatch.setattr(formhp_detach, "_HOST_DETACHED", True)
    monkeypatch.setattr(vh.BOSS, "pass_line", lambda: (44.0, 0.0728), raising=False)        # (ms, and ms a row: what a start without a group asks before it leaves somebody out)
    monkeypatch.setattr(T, "STATS", {"left_out": 0, "back": 0, "short": 0})
    monkeypatch.setattr(ta, "_MODEL", {"done": True, "tok": None, "form": "inst", "why": "test"})       # (no prompt here has a message inside, but for the tests that say so)


def _left_out(card, b, matched, *ahead):
    """The admission's question to ``b`` behind ``ahead`` in one plan, by the rule of the host at hand."""
    if HOST["group"]:
        return tw.waits(b, matched, list(ahead))
    return T.left_out(types.SimpleNamespace(page_size=card.page, tree_cache=card.tree, req_to_token_pool=card.pool), types.SimpleNamespace(can_run_list=list(ahead)), b)


def _brought():
    """(waits that brought what they were for, waits that did not), by the lines of the host at hand."""
    return (tw.AFTER["taken"], tw.AFTER["missed"]) if HOST["group"] else (T.STATS["back"] - T.STATS["short"], T.STATS["short"])


def _text(n, base=0):
    return [1000 + base + i for i in range(n)]


#: the second one beside the first one's ``n`` tokens
SECOND = {
    "the same prompt": lambda n: _text(n),
    "it goes on where the first one ends": lambda n: _text(n) + _text(200, 50_000),
    "another end, inside the last page": lambda n: _text(n - 30) + _text(300, 50_000),
    "they part on the grid": lambda n: _text(GRID) + _text(300, 50_000),
}


LENGTHS = {"64n-1": GRID - 1, "64n": GRID, "64n+1": GRID + 1}
#: where the second one goes on when it came while the first one was on the card (0 = nothing it could wait for, it computes its prompt beside it), and when both were in one plan. At 64n+1 the first one's own state
#: lies at 64n: whoever goes on behind that finds it, the same prompt can match a page less only
#: (part there: both know the token behind the place, but not the same one -- the key of the place holds it)
LATER = {"64n-1": (GRID - PAGE,) * 4, "64n": (GRID - PAGE,) * 4, "64n+1": (0, GRID, 0, 0)}
AT_ONCE = {"64n-1": (GRID - PAGE,) * 4, "64n": (GRID - PAGE,) * 4, "64n+1": (GRID - PAGE, GRID, GRID - PAGE, GRID - PAGE)}
CASES = [(n, who, i) for n in LENGTHS for i, who in enumerate(SECOND)]


def _one_reading(card, r):
    """Where ``r`` goes on, and that its state has read every token in front of that place once."""
    at = card.looks(r)
    ids = tuple(r.origin_input_ids)
    assert len(r.starts_from) == at, f"it goes on at {at} with a state that has read {len(r.starts_from)} tokens: {len(r.starts_from) - at} of them are read twice"
    assert tuple(r.starts_from) == ids[:at]
    return at


def _to_its_end(card, r):
    card.step(r)
    card.through(r)
    assert card.read[int(r.mamba_pool_idx)] == tuple(r.origin_input_ids), "its own end: every token once"


@pytest.mark.parametrize("n,who,i", CASES)
def test_who_came_while_the_first_one_was_computed(n, who, i):
    """R2z: the first one's pass is on the card already."""
    card = Card()
    a, b = card.comes("a", _text(LENGTHS[n])), card.comes("b", SECOND[who](LENGTHS[n]))
    card.step(a)
    s = types.SimpleNamespace(waiting_queue=[b], chunked_req=None, result_queue=[(types.SimpleNamespace(reqs=[a], chunked_req=None, forward_mode=types.SimpleNamespace(is_extend=lambda: True)), None)])
    assert tw.running_first(s) is (LATER[n][i] > 0), "a wait is for a state the second one can go on from, or there is none"
    if LATER[n][i]:
        card.through(a)
        assert _one_reading(card, b) == LATER[n][i]
        assert not tw.waits(b, LATER[n][i], []) and (tw.AFTER["taken"], tw.AFTER["missed"]) == (1, 0), "it brought what it was for"
    _to_its_end(card, b)


@pytest.mark.parametrize("n,who,i", CASES)
def test_both_in_one_plan(n, who, i):
    """The rule's first case: the second one is put back in the plan the first one is in, and the first one's step lays the state where the second one can go on."""
    card = Card()
    a, b = card.comes("a", _text(LENGTHS[n])), card.comes("b", SECOND[who](LENGTHS[n]))
    a.set_extend_range(0, LENGTHS[n])
    assert _left_out(card, b, 0, a)
    card.step(a)
    card.through(a)
    assert _one_reading(card, b) == AT_ONCE[n][i]
    assert not _left_out(card, b, AT_ONCE[n][i]) and _brought() == (1, 0)
    _to_its_end(card, b)


def _messages(monkeypatch):
    """The model's prompts consist of messages from here on: a state is laid where the last one starts, on the grid."""
    if HOST["group"]:
        monkeypatch.setenv("FLLIPER_PDFLIP_TURN_ANCHOR_TOKEN", str(TURN))
    else:
        ta.set_model_token(TURN, "inst", "test")
    assert ta.armed() == TURN


#: the last message starts one token in front of the grid, on it, one behind it; where the second one goes on: at the grid point in front of the start
STARTS = {GRID - 1: GRID - PAGE, GRID: GRID, GRID + 1: GRID}


@pytest.mark.parametrize("once", [True, False], ids=["in one plan", "one behind the other"])
@pytest.mark.parametrize("start", list(STARTS))
def test_the_common_beginning_ends_on_the_grid(monkeypatch, start, once):
    """The same conversation, another last message: what they share ends where it starts, n x 64 tokens in. The state laid there has read exactly these tokens, and the second one goes on from it."""
    _messages(monkeypatch)
    head, answers = _text(start), [TURN, 8, 9] if HOST["group"] else []             # (group D's model ends a prompt with the start of its answer)
    card = Card()
    a, b = card.comes("a", head + [TURN] + _text(1500, 50_000) + answers), card.comes("b", head + [TURN] + _text(300, 70_000) + answers)
    a.set_extend_range(0, len(a.origin_input_ids))
    if once:
        assert _left_out(card, b, 0, a)
    card.step(a)
    if not once:
        s = types.SimpleNamespace(waiting_queue=[b], chunked_req=None, result_queue=[(types.SimpleNamespace(reqs=[a], chunked_req=None, forward_mode=types.SimpleNamespace(is_extend=lambda: True)), None)])
        assert tw.running_first(s) is True
    card.through(a)
    assert _one_reading(card, b) == STARTS[start]
    if once:
        assert not _left_out(card, b, STARTS[start]) and _brought() == (1, 0)
    else:
        assert not tw.waits(b, STARTS[start], []) and (tw.AFTER["taken"], tw.AFTER["missed"]) == (1, 0)
    _to_its_end(card, b)


@pytest.mark.parametrize("once", [True, False], ids=["in one plan", "one behind the other"])
def test_another_key_shares_nothing(monkeypatch, once):
    """The same text under another key (another strength of the projection, another tenant): nobody waits, and the tree gives it nothing."""
    card = Card()
    a, b = card.comes("a", _text(GRID)), card.comes("b", _text(GRID) + _text(200, 50_000))
    b.extra_key = "abl"
    a.set_extend_range(0, GRID)
    if once:
        assert not _left_out(card, b, 0, a)
    card.step(a)
    s = types.SimpleNamespace(waiting_queue=[b], chunked_req=None, result_queue=[(types.SimpleNamespace(reqs=[a], chunked_req=None, forward_mode=types.SimpleNamespace(is_extend=lambda: True)), None)])
    assert tw.running_first(s) is False and getattr(b, tw.WAIT_ATTR, None) is None and not hasattr(b, T.WAITED)


@pytest.mark.parametrize("n", ["64n-1", "64n+1"])
def test_the_bench_shows_a_state_that_read_too_much(n):
    """The counter-check of the bench itself: a state filed a page too early is seen."""
    card = Card()
    a = card.comes("a", _text(LENGTHS[n]))
    card.step(a)
    card.through(a)
    for slot, read in list(card.read.items()):
        card.read[slot] = read + (0,) * PAGE
    with pytest.raises(AssertionError, match="64 of them are read twice"):
        _one_reading(card, card.comes("b", _text(LENGTHS[n]) + _text(200, 50_000)))
