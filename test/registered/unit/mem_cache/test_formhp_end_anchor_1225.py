# SPDX-License-Identifier: Apache-2.0
"""FORMHP-END-ANCHOR: every state the tree keeps has read exactly the tokens of the key it is filed under -- also where a prompt ends on the grid the states are kept on.

The tree is keyed by PAIRS of tokens, so a key of n pairs needs n + 1 tokens. Behind the end of a prompt there is no token yet: the key of 3392 tokens came out one pair short, was cut to whole pages, and the
state of 3392 tokens stood under 3328. Whoever resumed there read 64 tokens a second time. With pages of one token the state stands one token too early.

What runs here is the server's: the tree, the K/V rows, the state slots, the match with its copy of the state, the batch that is prepared, the rule which state a pass keeps, the indices the linear layers' backend
makes of it, the second tracks, the booking of a finished answer. The test's own is the arithmetic only: a "state" is a number every token changes, and so does their order -- a token read twice or left out shows.
After every pass ALL states and rows of the tree are read against the tokens of their keys."""
from __future__ import annotations

import itertools
import os
from array import array
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape  # noqa: E402
from flliper.srt.environ import envs  # noqa: E402
from flliper.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase  # noqa: E402
from flliper.srt.managers import schedule_batch as sb  # noqa: E402
from flliper.srt.managers.schedule_batch import Req, ScheduleBatch  # noqa: E402
from flliper.srt.managers.scheduler_components.batch_result_processor import SchedulerBatchResultProcessor  # noqa: E402
from flliper.srt.mem_cache.allocator import TokenToKVPoolAllocator  # noqa: E402
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator  # noqa: E402
from flliper.srt.mem_cache.cache_init_params import CacheInitParams  # noqa: E402
from flliper.srt.mem_cache.common import release_kv_cache  # noqa: E402
from flliper.srt.mem_cache.memory_pool import HybridLinearKVPool, HybridReqToTokenPool  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components import mamba_component as mc  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache  # noqa: E402
from flliper.srt.pdflip import turn_anchor as ta  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.srt.server_args import ServerArgs, set_global_server_args_for_scheduler  # noqa: E402
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

GRID, FULL, LIN, TRACK = 64, (1,), [0], 128
MOD = 1_000_003                                    # FP32 holds every number below it exactly
PAGES = {"pages of 64 (the Qwen)": 64, "pages of 1 (the Mistrals)": 1}


def read(state, ids):
    """The state after ``ids`` more tokens."""
    for t in ids:
        state = (state * 31 + int(t) + 7) % MOD
    return state


def text(n, seed=1):
    """``n`` tokens, no two neighbours alike and none of them small."""
    return [1000 + (seed * 7919 + i * 104729) % 50_000 for i in range(n)]


class World:
    """One server without a card."""

    def __init__(self, page, *, pairs=True, exact=True, interval=None, slots=60, size=16384):
        sa = ServerArgs(model_path="dummy", page_size=page)
        sa._mamba_cache_chunk_size = max(GRID, page)
        sa.max_running_requests, sa.disable_radix_cache, sa.enable_hierarchical_cache = 6, False, False
        sa.disable_overlap_schedule, sa.mamba_radix_cache_strategy = False, "extra_buffer"
        sa.mamba_checkpoint_interval, sa.mamba_track_interval = interval, TRACK
        set_global_server_args_for_scheduler(sa)
        self.page, self.sa, self.n = page, sa, itertools.count()
        with envs.FLLIPER_MAMBA_SSM_DTYPE.override("float32"):
            shape = Mamba2StateShape.create(tp_world_size=1, intermediate_size=64, n_groups=1, num_heads=1, head_dim=16, state_size=8, conv_kernel=4)
            params = Mamba2CacheParams(shape=shape, layers=LIN)
        self.pool = HybridReqToTokenPool(size=8, mamba_size=slots, mamba_spec_state_size=8, max_context_len=8192, device="cpu", enable_memory_saver=False, cache_params=params, mamba_layer_ids=LIN,
                                         enable_mamba_extra_buffer=True, enable_overlap_schedule=True)
        kv = HybridLinearKVPool(size=size, dtype=torch.bfloat16, page_size=page, head_num=1, head_dim=8, full_attention_layer_ids=list(FULL), device="cpu", enable_memory_saver=False,
                                mamba_pool=self.pool.mamba_pool)
        kw = dict(dtype=torch.bfloat16, device="cpu", kvcache=kv, need_sort=False)
        self.alloc = PagedTokenToKVPoolAllocator(size=size, page_size=page, **kw) if page > 1 else TokenToKVPoolAllocator(size=size, **kw)
        self.tree = UnifiedRadixCache(params=CacheInitParams(
            req_to_token_pool=self.pool, token_to_kv_pool_allocator=self.alloc, page_size=page, disable=False, sliding_window_size=None, tree_components=(ComponentType.FULL, ComponentType.MAMBA),
            enable_mamba_extra_buffer=True, enable_kv_cache_events=False, eviction_policy="lru", is_eagle=pairs))
        self.tree.__dict__["_pdflip_bigram_anchor_exact"] = bool(pairs and exact)      # (the profile's; read once a tree)
        self.states = self.pool.mamba_pool.mamba_cache.temporal[0].view(self.pool.mamba_pool.mamba_cache.temporal[0].shape[0], -1)
        self.rows = torch.full((size + 2 * page + 1,), -1, dtype=torch.int64)          # which token a K/V row holds
        self.sizes = (self.alloc.available_size(), self.pool.mamba_allocator.available_size())
        self.results = object.__new__(SchedulerBatchResultProcessor)

    # -------------------------------------------------------------------------------------------- one prompt, one answer
    def ask(self, ids, *, pieces=(), salt=None, answer=(), finish=True):
        """Read ``ids`` (cut at ``pieces``), write ``answer``. -> what the request found, and the state its first answer token is computed from."""
        req = Req(rid=f"r{next(self.n)}", origin_input_text="", origin_input_ids=array("q", ids), sampling_params=SamplingParams(temperature=0, max_new_tokens=max(1, len(answer))), vocab_size=100_000)
        req.extra_key, req.tokenizer = salt, None
        req.init_next_round_input(self.tree)
        found = len(req.prefix_indices)
        assert self.rows[req.prefix_indices].tolist() == list(ids[:found]), "the rows a request resumes on hold other tokens than its own"
        req.swa_uuid_for_lock = self.tree.inc_lock_ref(req.last_node).swa_uuid_for_lock
        req.cache_protected_len = found
        cuts = [c for c in pieces if found < c < len(ids)] + [len(ids)]
        for end in cuts:
            if end is not cuts[0]:
                req.init_next_round_input()                                             # a piece further, as the scheduler goes on with a cut prompt
            start = len(req.prefix_indices)
            req.set_extend_range(start, end)
            last = end == len(ids)
            batch = ScheduleBatch.init_new([req], self.pool, self.alloc, self.tree, NS(vocab_size=100_000, is_encoder_decoder=False), True, SpeculativeAlgorithm.NONE, chunked_req=None if last else req)
            batch.prepare_for_extend()
            after = self.forward(batch, req, start, end)
            if last:
                req.output_ids.append(int(answer[0]) if answer else 77)
                self.tree.cache_unfinished_req(req)
            else:
                self.tree.cache_unfinished_req(req, chunked=True)
            self.check()
        for i, tok in enumerate(answer):                                                # token i goes in, token i + 1 comes out
            after = self.decode(req, int(tok), after)
            req.output_ids.append(int(answer[i + 1]) if i + 1 < len(answer) else 78)
            self.decoded(req)
        if finish:
            release_kv_cache(req, self.tree, is_insert=True)
            self.check()
        return NS(found=found, state=after if not answer else None, first=self.last_first, req=req)

    def forward(self, batch, req, start, end):
        """The card: the slot copies of the runner, the pass, the states it keeps."""
        st, ids, act = self.states, batch.reqs[0].full_untruncated_fill_ids, int(req.mamba_pool_idx)
        if batch.mamba_clear_indices is not None:
            st[batch.mamba_clear_indices.long()] = 0
        if batch.mamba_cow_src_indices is not None:
            st[batch.mamba_cow_dst_indices.long()] = st[batch.mamba_cow_src_indices.long()]
        s0 = int(st[act, 0])
        h, s = [], s0
        for i, t in enumerate(ids[start:end]):
            if i % GRID == 0:
                h.append(s)
            s = read(s, [t])
        st[act, 0] = s
        self.rows[batch.out_cache_loc.long()] = torch.tensor(list(ids[start:end]))
        if bool(batch.mamba_track_mask.any()):
            fb = NS(**{k: getattr(batch, k) for k in ("mamba_track_mask", "mamba_track_indices", "mamba_track_seqlens")}, extend_seq_lens=torch.tensor([end - start]), extend_prefix_lens=torch.tensor([start]))
            with_h, to_h, with_last, to_last = MambaAttnBackendBase._init_track_ssm_indices(NS(device="cpu"), torch.tensor([act]), fb)
            if with_h.numel():
                st[to_h.long(), 0] = torch.tensor([float(h[int(i)]) for i in with_h])
            if with_last.numel():
                st[to_last.long()] = st[with_last.long()]
        second = getattr(batch, "pdflip_turn_tracks", None)
        for slot, at in zip(second.slots, second.targets) if second is not None else ():
            st[slot.long(), 0] = float(h[(at - start) // GRID] if at < end else s)
        if second is not None:
            for kind in second.required():
                second.wrote_whole(kind)
        self.last_first = s
        return s

    def decode(self, req, tok, state):
        at, own = req.kv_allocated_len, self.pool.req_to_token[req.req_pool_idx]
        self.pool.write((req.req_pool_idx, slice(at, at + 1)), self.alloc.alloc(self.page)[:1] if at % self.page == 0 else own[at - 1: at] + 1)
        req.kv_allocated_len += 1
        self.rows[int(self.pool.req_to_token[req.req_pool_idx, req.kv_committed_len])] = tok
        req.kv_committed_len += 1
        state = read(state, [tok])
        self.states[int(req.mamba_pool_idx), 0] = state
        if req.kv_committed_len % TRACK == 0:                                           # (prepare_for_decode's mask)
            self.states[int(req.mamba_ping_pong_track_buffer[req.mamba_next_track_idx]), 0] = state
        return state

    def decoded(self, req):
        batch = NS(spec_algorithm=SpeculativeAlgorithm.NONE, req_to_token_pool=self.pool, mamba_track_rows_cpu=None)
        self.results._mamba_prefix_cache_update(req, batch, NS(num_correct_drafts_per_req_cpu=None), 0)

    # ------------------------------------------------------------------------------------------------- the tree against its keys
    def nodes(self):
        todo = [(self.tree.root_node, [])]
        while todo:
            node, before = todo.pop()
            own = [] if node is self.tree.root_node else list(node.key.token_ids[: len(node.key)])
            path = before + [int(t) for t in own]
            if own:
                yield node, path
            todo += [(c, path) for c in node.children.values()]

    def check(self):
        n = 0
        for node, path in self.nodes():
            rows, state = node.component_data[ComponentType.FULL].value, node.component_data[ComponentType.MAMBA].value
            if rows is not None:
                assert self.rows[rows.long()].tolist() == path[len(path) - len(rows):], f"rows of other tokens under a key of {len(path)}"
            if state is not None:
                n += 1
                got, want = int(self.states[int(state), 0]), read(0, path)
                assert got == want, f"WRONG STATE: under a key of {len(path)} tokens stands a state that has not read exactly these"
        return n

    def kept(self):
        return sorted(len(path) for node, path in self.nodes() if node.component_data[ComponentType.MAMBA].value is not None)

    def whole(self):
        """Everything is somebody's exactly once: with no request left, what is not free is the tree's."""
        rows = [int(r) for node, _p in self.nodes() for r in (node.component_data[ComponentType.FULL].value if node.component_data[ComponentType.FULL].value is not None else ())]
        slots = [int(node.component_data[ComponentType.MAMBA].value) for node, _p in self.nodes() if node.component_data[ComponentType.MAMBA].value is not None]
        assert len(rows) == len(set(rows)) and len(slots) == len(set(slots))
        assert (self.alloc.available_size() + len(rows), self.pool.mamba_allocator.available_size() + len(slots)) == self.sizes, "rows or slots nobody has, or somebody has twice"


@pytest.fixture(params=list(PAGES.values()), ids=list(PAGES))
def page(request):
    return request.param


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_PDFLIP_GROUP", "FLLIPER_FORMHP", "FLLIPER_PDFLIP_FORK_ANCHOR_TOKEN", "FLLIPER_PDFLIP_TURN_ANCHOR_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    monkeypatch.setenv("FLLIPER_FORMHP", "1")


LENGTHS = [n * GRID + d for n in (1, 2, 3, 53) for d in (-1, 0, 1)]


@pytest.mark.parametrize("n", LENGTHS)
def test_the_next_question_starts_from_a_state_of_exactly_its_beginning(page, n):
    """The device's case: a list and a question, the same list and another question, the first one again, the conversation gone on -- each computed from what the tree has, and as if it had nothing."""
    w, ids = World(page), text(n)
    w.ask(ids)
    for other in (ids[: max(1, n - 9)] + text(9, 5), ids, ids + [77] + text(30, 3), ids[: n // 2] + text(40, 4), ids[: n // GRID * GRID] + text(64, 6)):
        got = w.ask(other)
        assert got.first == read(0, other), f"resumed at {got.found} of {len(other)}: not the state of these tokens"
    w.whole()


@pytest.mark.parametrize("n", [x for x in LENGTHS if x > GRID + 1])
def test_a_prompt_on_the_grid_keeps_a_state_and_the_next_question_finds_it(page, n):
    """Nothing is thrown away for it: the state one grid point earlier is kept, and whoever shares the prompt up to there starts there."""
    w, ids = World(page), text(n)
    w.ask(ids)
    last = (n - 1) // GRID * GRID                                                       # the deepest grid point with a token behind it
    assert max(w.kept()) == last
    assert w.ask(ids[: last + 1] + text(30, 5)).found == last


@pytest.mark.parametrize("pieces", [(64,), (128,), (64, 128), (100,), (192,), (191,), (193,), (64, 192)])
@pytest.mark.parametrize("n", [256, 255, 257, 320])
def test_a_prompt_read_in_pieces(page, n, pieces):
    """The end of a piece is no end of a prompt: the next token is known, its state is kept at the end itself. The last piece may be shorter than the grid, or one grid step long."""
    w, ids = World(page), text(n)
    w.ask(ids, pieces=pieces)
    if all(c % GRID == 0 for c in pieces):
        assert max(w.kept()) == (n - 1) // GRID * GRID
    for other in (ids[:-5] + text(5, 9), ids + [77, 5, 6]):
        assert w.ask(other).first == read(0, other)
    w.whole()


@pytest.mark.parametrize("n,out", [(100, 28), (100, 27), (100, 29), (128, 128), (127, 129), (129, 127), (64, 64), (192, 64), (130, 254), (250, 6)])
def test_an_answer_that_ends_on_the_grid(page, n, out):
    """The end of an answer (n + out tokens read): with the last answer token behind it the state has its key, and the next turn starts there; the decode keeps a state every 128 tokens."""
    w, ids, ans = World(page), text(n), text(out, 8)
    w.ask(ids, answer=ans)
    nxt = ids + ans + [78] + text(20, 2)
    got = w.ask(nxt)
    assert got.first == read(0, nxt)
    if (n + out) % TRACK == 0:
        assert got.found == n + out                                                    # the end of the answer itself is where the next turn starts
    w.whole()


def test_an_answer_of_one_token(page):
    """The request ends with the pass that read its prompt: the finished booking, not the running one, files the prompt's end."""
    for n in (128, 192, 193):
        w, ids = World(page), text(n)
        req = w.ask(ids, finish=False).req
        release_kv_cache(req, w.tree, is_insert=True)
        w.check()
        assert w.ask(ids[:-3] + [1, 2, 3]).first == read(0, ids[:-3] + [1, 2, 3])
        w.whole()


@pytest.mark.parametrize("shared", [128, 127, 129, 192, 256])
def test_a_second_prompt_with_the_same_beginning(page, shared):
    """Two conversations that part at ``shared``: the second one's pass keeps a state where they part (the branch track), beside its own at its end -- on the grid or not."""
    for n in (shared + 64, shared + 128, shared + 100):
        w, head = World(page), text(shared)
        a, b, c = (head + text(n - shared, s) for s in (11, 12, 13))
        for ids in (a, b, c, a[:-1] + [9], b[:-1] + [9]):
            assert w.ask(ids).first == read(0, ids)
        w.whole()


TURN = 9


def chat(n, seed=1):
    """``n`` tokens as a chat template lays them: turns that begin with one token, the last one the generation prompt of four."""
    return [TURN, *text(n // 2, seed), TURN, *text(n - n // 2 - 6, seed + 1), TURN, 21, 22, 23]


@pytest.fixture(params=[True, False], ids=["a slot for its own anchor", "no slot is free for it"])
def room(request, monkeypatch):
    """A chat prompt lays one more state where its generation prompt begins, when a slot is free (``turn_anchor``: ``state=slot`` / ``state=split_only``)."""
    monkeypatch.setenv(ta.TOKEN_ENV, str(TURN))
    if not request.param:
        monkeypatch.setattr(ta, "_alloc_slot", lambda batch: None)
    return request.param


@pytest.mark.parametrize("n", [191, 192, 193, 320, 53 * GRID])
def test_a_chat_prompt(page, n, room):
    """The next turn, a sibling with another last message, the same question again -- with the template's own anchor and without room for it."""
    w, ids, ans = World(page), chat(n), text(5, 7)
    assert len(ids) == n
    w.ask(ids, answer=ans)
    for other in (ids + ans + [78, TURN, *text(30, 9), TURN, 21, 22, 23], ids[: n - 3] + text(40, 4), ids):
        got = w.ask(other)
        assert got.first == read(0, other)
    assert (n - 1) // GRID * GRID in w.kept() or page == 1
    w.whole()


def test_a_fixed_spacing_of_the_states(page):
    """``--mamba-checkpoint-interval``: the same rule where the place is a multiple of the spacing."""
    w = World(page, interval=128)
    for n in (128, 256, 384, 257, 255, 320):
        ids = text(n, n)
        w.ask(ids)
        nxt = ids[:-4] + [1, 2, 3, 4]
        assert w.ask(nxt).first == read(0, nxt)
    w.whole()


def test_salts_and_a_long_series(page):
    """Many prompts through one tree that has to throw things out, half of them on the grid."""
    w = World(page, slots=24, size=4096)
    for i in range(60):
        n = (i % 7 + 2) * GRID + (i * 5) % 3 - 1
        ids = text(n, 20 + i % 5)
        ids = ids[: n - 6] + text(6, i)
        assert w.ask(ids, salt=("s" if i % 4 == 0 else None), answer=text(i % 9, 3) if i % 3 == 0 else ()).first is not None
        assert w.ask(ids, salt=("s" if i % 4 == 0 else None)).first == read(0, ids)


# ------------------------------------------------------------------------------------------------------------------------------------------- without the rule
@pytest.mark.parametrize("n", [128, 192, 53 * 64])
def test_without_the_rule_the_state_stands_too_early(page, n, monkeypatch):
    monkeypatch.setattr(mc, "state_has_key", lambda *a: True)
    with pytest.raises(AssertionError, match="WRONG STATE"):
        World(page).ask(text(n))
    World(page).ask(text(n + 1))                                                        # one token more or less: no difference
    World(page).ask(text(n - 1))


def test_without_the_rule_a_chat_was_right_only_while_its_own_anchor_had_a_slot(page, room, monkeypatch):
    """Pages of 64: the template's anchor lies where the short key ends, it is filed first, and the state of the whole prompt is thrown away behind it. Without a slot, or with pages of one token: nothing in the way."""
    monkeypatch.setattr(mc, "state_has_key", lambda *a: True)
    if room and page == 64:
        World(page).ask(chat(192))
        return
    with pytest.raises(AssertionError, match="WRONG STATE"):
        World(page).ask(chat(192))


def test_the_net_under_it_alone(page, monkeypatch):
    """A pass that still keeps the state of the whole step (another way of choosing the place): the tree declines it by name and the prompt's rows stay with the request until its end."""
    monkeypatch.setattr(sb, "_end_anchor_back", lambda *a: False)
    w, ids = World(page), text(192)
    said = []
    monkeypatch.setattr(mc.logger, "warning", lambda m, *a: said.append(m % a if a else m))
    w.ask(ids)
    assert any("FORMHP-END-ANCHOR n=1" in s and "token 192" in s for s in said) and not w.kept()
    nxt = ids[:-3] + [1, 2, 3]
    assert w.ask(nxt).first == read(0, nxt)
    w.whole()


# ---------------------------------------------------------------------------------------------------------------------------------------------- who is not meant
def test_other_trees_keep_what_they_had(page, monkeypatch):
    """Keys of single tokens (no pairs): the state of a whole prompt has its key. The far group of a pair of servers: its reader counts with the short key."""
    w = World(page, pairs=False)
    w.ask(text(192))
    assert w.kept() == [192]
    req = NS(full_untruncated_fill_ids=array("q", text(192)))
    pairs = NS(is_eagle=True, bigram_anchor_exact=True)
    assert mc.state_has_key(pairs, req, 191) and not mc.state_has_key(pairs, req, 192)
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "P")
    assert mc.state_has_key(pairs, req, 192)
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    assert mc.state_has_key(NS(is_eagle=True, bigram_anchor_exact=False), req, 192) and mc.state_has_key(None, req, 192) and mc.state_has_key(pairs, NS(), 192)
    pages = NS(is_eagle=True, bigram_anchor_exact=True, page_size=64)
    assert mc.state_has_key(pages, req, 128) and not mc.state_has_key(pages, req, 164) and mc.state_has_key(pairs, req, 164)


def test_the_step_that_is_asked():
    pairs, req = NS(is_eagle=True, bigram_anchor_exact=True), NS(full_untruncated_fill_ids=array("q", text(256)))
    back = lambda a, n: sb._end_anchor_back(req, pairs, a, n, GRID)  # noqa: E731
    assert back(0, 256) and back(128, 128) and back(192, 64)
    assert not back(0, 128) and not back(0, 192) and not back(64, 128)                 # a piece's end: the next token is known
    assert not back(200, 56) and not back(0, 0) and not sb._end_anchor_back(req, None, 0, 256, GRID)
