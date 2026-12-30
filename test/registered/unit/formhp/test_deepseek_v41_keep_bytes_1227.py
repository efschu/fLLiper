# SPDX-License-Identifier: Apache-2.0
"""DS41 PREFIX: what keeping a conversation takes of the card, against what is booked for it (an allocation nobody has booked is a fault, however small; start 44 of 27.12. ended at 20 MiB).

* What stands from the start on (the rounds' ring, the windows between two pieces, the drafter's ring) is the plan's post to the byte.
* Every copy is made inside a prompt's pass, whose memory pool is the piece's price; at the checkpoint's own sizes the largest takes less than the least any pass is priced at.
* Beside a pass there is one thing: the tree's lists of places, a post in the card's books.

On a card the bytes are the allocator's own counts, elsewhere those of every tensor the code makes for as long as somebody holds its memory."""
import dataclasses
import contextlib
import types
from array import array

import numpy as np
import pytest
import torch
from test_deepseek_v41_keep_1227 import Chat, make_toy, text_of
from test_deepseek_v41_step_1227 import DEV, first_of_equals, small, torch_forms  # noqa: F401
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_construct as FC
from flliper.srt.managers import schedule_batch as SB
from flliper.srt.mem_cache import radix_cache as RC
from flliper.srt.mem_cache import state_radix_cache as SR
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from flliper.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from flliper.srt.mem_cache.cache_init_params import CacheInitParams
from flliper.srt.mem_cache.memory_pool import ReqToTokenPool
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_keep as KEEP
from flliper.srt.models import deepseek_v41_server as SV
from flliper.srt.models.deepseek_v41_dspark import Drafter
from flliper.srt.models.deepseek_v41_server import widest
from flliper.srt.models.deepseek_v41_step import Fixed, standing_rows
from flliper.srt.sampling.sampling_params import SamplingParams

MIB, WIDE, STAGES, TARGETS, HIDDEN, WIDTH = 1 << 20, widest(), 3, (37, 38, 39), 5120, 512   # (config.json of DeepSeek-V4.1-Flash-1214; rounds as wide as the server makes them, and as the plan books them)
TEXT = dict(num_hidden_layers=40, sliding_window=128, head_dim=WIDTH, index_head_dim=128, compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3, kv_source_layer_ids=[2, 8, 14, 20],
            num_nextn_predict_layers=STAGES)


class Held(TorchDispatchMode):
    """The card of a test without one: ``now`` = the bytes of the tensors the code has made and somebody still holds. A tensor made of the host's alone is the host's; ``.to(device)`` and ``.cpu()`` go over."""

    def __init__(self, mp):
        super().__init__()
        self.refs, self.host, self.going, self.peak, self.born = {}, [], None, 0, 0
        to, cpu = torch.Tensor.to, torch.Tensor.cpu

        def over(t, where):
            self.going = where
            try:
                return t.clone()
            finally:
                self.going = None

        mp.setattr(torch.Tensor, "to", lambda t, *a, **kw: over(t, "card") if a and isinstance(a[0], (torch.device, str)) else to(t, *a, **kw))
        mp.setattr(torch.Tensor, "cpu", lambda t: over(t, "host") if not self._hosts(t) else t)
        self.real = cpu

    def _hosts(self, t):
        return any(r == StorageWeakRef(t.untyped_storage()) for r in self.host)

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        given = [t for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)]
        known = {t.untyped_storage()._cdata for t in given}
        hosts = self.going == "host" or self.going is None and bool(given) and all(self._hosts(t) for t in given)
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.untyped_storage()._cdata not in known:
                st = t.untyped_storage()
                if hosts:
                    self.host = [r for r in self.host if not r.expired()] + [StorageWeakRef(st)]
                elif st._cdata not in self.refs or self.refs[st._cdata][0].expired():
                    self.refs[st._cdata] = StorageWeakRef(st), st.nbytes(), self.born
        self.peak = max(self.peak, self.now)
        return out

    @property
    def now(self):
        self.refs = {k: r for k, r in self.refs.items() if not r[0].expired()}
        return sum(n for _r, n, _b in self.refs.values())

    def took(self, fn):
        """(the most it held at once, what it has left behind)"""
        before, self.peak = self.now, 0
        self.peak = before
        with self:
            fn()
        return self.peak - before, self.now - before


class Counted:
    """The same by the card's allocator."""

    def took(self, fn):
        torch.cuda.synchronize(), torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        fn()
        return torch.cuda.max_memory_allocated() - before, torch.cuda.memory_allocated() - before


def packed(name, x, n):
    """What ``_Trunk.lin`` allocates for a few hundred rows: the rows in fp16, the kernel's room for them, the product in fp32."""
    a = x.to(torch.float16).contiguous()
    y, had = torch.zeros((x.shape[0], n), device=x.device), torch.empty_like(a)
    return y + 0 * had[:, :1].float().nan_to_num().sum()


@pytest.fixture
def real(monkeypatch):
    """The keeper over buffers of the checkpoint's own widths, for 40 000 tokens."""
    c = small(dict(layers=40, hidden=HIDDEN, head_dim=WIDTH, window=128, ratios=tuple(TEXT["compress_ratios"][:40]), kv_sources=(2, 8, 14, 20), index_sources=(2, 8, 14, 20, 24, 28, 32, 36),
                   candidate_layer=20, rope_dim=64))
    shapes = lambda n: torch.ones((128 if "indexer.wk" in n else WIDTH if "compressor" in n else HIDDEN if "main_norm" in n else WIDTH, 1)[: 1 if "norm" in n else 2], device=DEV)  # noqa: E731
    text = D.V41Text(c, lambda n, x: packed(n, x, HIDDEN if "main_proj" in n else WIDTH), shapes, None, DEV, None)
    text.back = KEEP.BACK
    f = Fixed(text, 40000, wide=WIDE, spare=KEEP.SPARE, reads=max(SV.read_widths()))
    d = Drafter(text, dict(dspark_block_size=5, num_nextn_predict_layers=STAGES, dspark_num_experts_per_tok=3, dspark_target_layer_ids=TARGETS, dspark_noise_token_id=1), None, None, WIDE)
    m = types.SimpleNamespace(text=text, fixed=f, drafter=d, _round=None)
    k = KEEP.Keeper(m, 512, 48)
    at = {}
    k.tree = types.SimpleNamespace(pages=lambda v: np.asarray(v, np.int32)[::2] // 2, drop_oldest=lambda but=None: False, anchor=lambda ids, key, first: at["anchor"])
    return types.SimpleNamespace(c=c, f=f, d=d, k=k, m=m, at=at, text=text)


def test_what_stands_is_what_the_plan_books(real, monkeypatch):
    """To the byte: the bytes a token of the plan are the tables' rows and the tree's list, gdn_spec_state_gib the three places of the raw K rows (it was 10 MiB for the 23 that stand there) and what the
    tables have behind the context."""
    import flliper.srt.formhp_loader_plan as LP
    import flliper.srt.formhp_model_geometry as MG
    from flliper.srt.formhp_plan import FormHPPosts

    monkeypatch.setattr(LP, "read_tensor_table", lambda d: [])
    monkeypatch.setattr(MG, "read_config", lambda d: {"text_config": TEXT})
    assert FC._measure_posts_ds41(FormHPPosts.section_2_3(mtp_gib=0.0), "a model")[0].kv_bytes_per_token == 1040      # (the tree's lists are in host RAM: mem_cache/host_lists)
    monkeypatch.setenv("FLLIPER_FORMHP_HOST_LISTS", "0")
    posts = FC._measure_posts_ds41(FormHPPosts.section_2_3(mtp_gib=0.0), "a model")[0]
    f, ctx, lists = real.f, real.f.ctx, KEEP.LIST_BYTES
    windows = f.window.nbytes + f.between.nbytes + real.d.window.nbytes + sum(t.nbytes for h in (*f.half.values(), *f.open.values()) for t in h)
    tables = sum(t.nbytes for d in (f.rows, f.keys) for t in d.values())
    stands = round(posts.gdn_spec_state_gib * 2**30)
    assert posts.kv_bytes_per_token == 1040 + lists and posts.kv_bytes_per_token * ctx + stands == tables + windows + lists * ctx and 29 * MIB < windows < stands < 35 * MIB
    assert WIDE == 16 and real.f.window.shape[1] == 273 and real.f.between.shape[1] == 135 and real.d.window.shape[1] == 184
    monkeypatch.setenv(KEEP.ENV, "0")
    posts = FC._measure_posts_ds41(FormHPPosts.section_2_3(mtp_gib=0.0), "a model")[0]
    assert round(posts.gdn_spec_state_gib * 2**30) == stands - 4 * WIDTH * (40 * (KEEP.SPARE + 2 * KEEP.BACK) + STAGES * KEEP.BACK) and posts.kv_bytes_per_token == 1040
    assert standing_rows(128, 6) == (145, 127, 146) and standing_rows(128, WIDE) == (175, 127, 176)
    assert standing_rows(128, WIDE, 8, 10, 128) == (273, 135, 184) and standing_rows(128, WIDE, 8, 10, 32) == (185, 135, 184), "the longer one of the two, and the drafter's as it was"


def test_every_copy_at_the_checkpoint_s_sizes(real, monkeypatch):
    """The most each step holds at once. All of them run inside a pass, one after the other, in front of its first block or behind its last one: the least a pass is priced at has to hold the largest."""
    card, k, f, c, took = Counted() if DEV == "cuda" else Held(monkeypatch), real.k, real.f, real.c, {}
    rows = lambda *shape: D.quant_e4m3(torch.randn(shape, device=DEV))  # noqa: E731
    one, two = [types.SimpleNamespace(rid=r, origin_input_ids=np.arange(30000) % 977 + i, extra_key=None, prefix_indices=None) for i, r in enumerate("ab")]
    for name in ("_save", "_load", "_stand", "_catch_end"):                                     # (each by itself, wherever it is called from)
        real_one = getattr(k, name)

        def step(*a, name=name, real_one=real_one):
            got = []
            peak, left = card.took(lambda: got.append(real_one(*a)))
            took[name] = max(took.get(name, (0, 0)), (peak, left))
            return got[0]

        monkeypatch.setattr(k, name, step)
    st = k.begin(one, 0)
    k.before(st, one.origin_input_ids[:29999])
    st.window, st.pos = [rows(135, WIDTH) for _ in range(c.layers)], 29999
    st.tapped = {l: torch.randn((136, HIDDEN), device=DEV) for l in TARGETS}
    m = types.SimpleNamespace(drafter=real.d, home=torch.device(DEV), round_pos=torch.zeros(WIDE, dtype=torch.int64, device=DEV), _along=torch.arange(WIDE, device=DEV))
    from flliper.srt.models.deepseek_v41_server import DeepseekV41ForCausalLM as M

    took["read_prompt"] = card.took(lambda: M.read_prompt(m, st, st.pos))
    took["piece"] = card.took(lambda: k.piece(st, True))
    took["keep"] = card.took(st.keep)
    a, = k.fresh
    assert a.form == a.drafts_form == "fp8" and a.nbytes() == (40 * 135 + STAGES * 135) * 528 and not st.tapped
    assert all(w.data_ptr() == f.between[l].data_ptr() for l, w in enumerate(st.window))
    real.at["anchor"], a.marks = a, 1
    k.stands(np.arange(100, 100 + 14999, dtype=np.int32)), k.anchors(29999, False)
    f.enter(st)
    f.top += 10
    k.last, k.st = 0, st
    end, = k.anchors(29999, True)                                                               # the end of an answer, in the rings
    end.marks = 1
    k.begin(two, 0)                                                                             # it goes out of them, 14 999 pages of rows to the host ...
    one.prefix_indices = np.arange(200, 200 + 29992)
    k.begin(one, 29992)                                                                         # ... and back
    assert k.count["saved"] == 14999 and k.count["loaded"] == 14996 and k.count["refused"] == 0
    mib = {n: round(p / MIB, 1) for n, (p, _left) in took.items()}
    print("DS41 PREFIX bytes of the card, MiB at the most:", mib)
    assert all(left <= 0 for _p, left in took.values()), took                                   # nothing stays
    assert max(mib.values()) < 30 and max(p for n, (p, _l) in took.items() if n != "read_prompt") < 9 * MIB, mib
    assert took["keep"][0] == took["_save"][0] == took["_load"][0] == 0                         # (the rows go straight from the tables and into them)
    monkeypatch.setattr(CF, "SHORT_TOOK", type(CF.SHORT_TOOK)([0] * CF.SHORT_SURE, maxlen=CF.SHORT_KEEP))
    assert 2 * max(p for p, _l in took.values()) < CF.short_pass_bytes(1) == CF.SHORT_ROOM      # (the least price there is, for passes that took nothing at all)


@pytest.mark.skipif(DEV != "cpu", reason="the card is played on the CPU")
def test_nothing_is_made_for_a_conversation_beside_a_pass(monkeypatch):
    """Whatever a prompt's forward makes for later is made inside the pass, and nothing made there stays (it would hold the pass's memory). Beside it: the rows it answers with."""
    x = Chat(make_toy((1, 3)), monkeypatch, right=0.9, rows_mib=90 * 200 / 2**20)               # (room for 90 pages: the oldest leaves have to go)
    monkeypatch.setattr(KEEP, "APART", 24)
    card, beside, survived, gone, drop = Held(monkeypatch), [], [], [], x.tree.drop_oldest
    monkeypatch.setattr(x.tree, "drop_oldest", lambda but=None: (gone.append(card.born), drop(but))[1])
    assert x.keeper.places == 90

    class Pass:
        def __enter__(self):
            card.born = 1
            return False

        def __exit__(self, *exc):
            card.born = 2
            return False

    x.s._prompt_pass = lambda fb, n: Pass()
    read = x._read

    def measured(req, first, n, whole):
        card.born, card.refs, out = 0, {}, []
        with card:
            out.append(read(req, first, n, whole))
        _ = card.now
        mine = {t.untyped_storage()._cdata for t in out}
        beside.append(sum(b for key, (_r, b, born) in card.refs.items() if born == 2 and key not in mine))
        survived.append(sum(b for key, (_r, b, born) in card.refs.items() if born == 1 and key not in mine))
        return out[0]

    ids, other = text_of(150, 1), text_of(120, 2)
    x.ask(other[:90], 3, pieces=(40, 30), judged=False)                                         # (the toy makes its weights when they are first asked for)
    x._read = measured
    for turn in range(3):
        _c, said = x.ask(ids, 6, pieces=(50, 40), judged=False)
        x.ask(other, 3, pieces=(60,), judged=False)
        ids = ids + said + text_of(5, turn)
    x.ask(ids, 3, logprob=True, judged=False)
    assert len(beside) >= 10 and x.keeper.count["saved"] and x.keeper.count["loaded"] and set(gone) == {2}         # (rows leave behind an answer)
    assert max(beside) == max(survived) == 0, (beside, survived)


@pytest.mark.parametrize("n", [3000, 60000, 200000])
def test_the_tree_s_lists_are_a_post(monkeypatch, n):
    """Its lists of places live on the card (int64, 8 bytes a token): what it makes of them at once while a piece is taken in, asked for, and at the end of an answer, against the post in the card's books."""
    monkeypatch.setitem(CF._TREE_CACHE, "tc", None)
    monkeypatch.setattr(CF, "_swap_installed", lambda: False)
    assert CF.side_transient_bytes() == (0, 0)
    keeper = types.SimpleNamespace(page=2, req=None, reset=lambda: None, nothing=lambda *a: None, there=lambda pages: len(pages), agrees=lambda ids: len(ids), stands=lambda pages: None,
                                   anchors=lambda good, over: [], trim=lambda mine: None, serves=lambda *a: None, forget=lambda pages: None, let_go=lambda a: None,
                                   leave=lambda seat: None, expects=lambda req, pages: None, tell=lambda a: None, about=contextlib.nullcontext,
                                   of=lambda req: "its place" if req is keeper.req else None)
    pool, alloc = ReqToTokenPool(1, n + 64, DEV, False), PagedTokenToKVPoolAllocator(2 * n, 2, torch.float32, DEV, None, False)
    tree = SR.StateRadixCache(CacheInitParams(disable=False, req_to_token_pool=pool, token_to_kv_pool_allocator=alloc, page_size=2), keeper)
    CF.register_tree_cache(tree)
    assert CF.side_transient_bytes() == (0, 0)                                                  # nobody has asked yet
    card = Counted() if DEV == "cuda" else Held(monkeypatch)
    req = keeper.req = SB.Req("r", None, array("q", (np.arange(n) % 911).astype(np.int64).tobytes()), SamplingParams(max_new_tokens=4))
    took = [card.took(lambda: req.init_next_round_input(tree))[0]]
    post, one = CF.tree_lists_bytes(), 8 * n
    assert CF.side_transient_bytes() == (post, 0) and post % (2 * MIB) == 0 and 3 * one <= post < 3 * one + (20 if one > MIB else 2) * MIB
    assert CF._ahead_text(5 * MIB + post) == f"5 + tree lists {post // MIB}" and CF._ahead_text(0) == "0"
    tree.inc_lock_ref(req.last_node)
    req.req_pool_idx = pool.alloc([req])[0]
    pool.req_to_token[req.req_pool_idx, :n] = alloc.alloc(n)
    for end in (n // 4 * 2, n):
        req.set_extend_range(0, end)
        assert not tree.owed
        req.kv_committed_len = end
        took.append(card.took(lambda: tree.cache_unfinished_req(req, chunked=True))[0])
    monkeypatch.setattr(SB, "get_server_args", lambda: types.SimpleNamespace(strip_thinking_cache=False))
    again = SB.Req("s", None, req.origin_input_ids, SamplingParams(max_new_tokens=4))
    took.append(card.took(lambda: tree.match_prefix(MatchPrefixParams(key=RC.RadixKey(again.origin_input_ids, None), req=again)))[0])
    took.append(card.took(lambda: tree.cache_finished_req(req))[0])
    req.prefix_indices = None
    kept, todo = 0, [tree.root_node]
    while todo:
        node = todo.pop()
        kept, todo = kept + (node.value.nbytes if node is not tree.root_node else 0), todo + list(node.children.values())
    assert kept == KEEP.LIST_BYTES * n                                                          # what stays of them, a part of the plan's bytes a token
    assert 2 * one <= max(took) <= 3 * one + (4096 if DEV == "cpu" else 8192 * 4) <= post + 32768, (took, one, post)
    # a short prompt, and the token pool has fewer places left than it takes: a leaf has to go, and the post is that one's
    alloc.alloc(alloc.available_size() - 10)
    leaf, tree.at_hand = max(len(x.key) for x in tree.evictable_leaves), 8
    assert leaf == n - n // 4 * 2 and CF.tree_lists_bytes() == 2 * MIB
    tree.at_hand = 12
    post = CF.tree_lists_bytes()
    assert 24 * leaf <= post < 24 * leaf + (20 if 8 * leaf > MIB else 2) * MIB
    freed = card.took(lambda: tree.evict(SR.EvictParams(num_tokens=1)))[0]
    assert tree.total_size() == n - leaf and 8 * leaf <= freed <= 24 * leaf + 65536 <= post + 65536, (freed, leaf, post)


def test_no_other_model_has_that_post(monkeypatch):
    """The file is every model's: with any other cache of the runtime, with none and with a test's stand-in the post is 0, and the books and their words are what they were."""
    import importlib
    import inspect
    from unittest.mock import MagicMock

    from flliper.srt.mem_cache.base_prefix_cache import BasePrefixCache

    for name in ("chunk_cache", "mamba_radix_cache", "swa_radix_cache", "pure_swa_radix_cache", "unified_radix_cache", "hiradix_cache"):
        try:
            importlib.import_module("flliper.srt.mem_cache." + name)
        except ModuleNotFoundError:                                                             # (one of a model that is served no more)
            pass
    kinds, todo = [], [BasePrefixCache]
    while todo:
        todo += (more := todo.pop().__subclasses__())
        kinds += [c for c in more if c.__module__.startswith("flliper.") and not inspect.isabstract(c)]
    others = [c for c in kinds if not issubclass(c, SR.StateRadixCache)]
    assert {"RadixCache", "ChunkCache", "UnifiedRadixCache", "MambaRadixCache"} <= {c.__name__ for c in others} and len(kinds) == len(others) + 1
    monkeypatch.setitem(CF._TREE_CACHE, "tc", None)
    monkeypatch.setattr(CF, "_swap_installed", lambda: False)
    for tree in (None, MagicMock(), *(object.__new__(c) for c in others)):
        CF.register_tree_cache(tree)
        assert CF.tree_lists_bytes() == 0 and CF.side_transient_bytes() == (CF.state_check_bytes(), 0), tree
        assert CF._ahead_text(77 * MIB) == "77" and CF._ahead_text(0) == "0"
