# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1225: a recurrent state lies in the tree under the text it has read, to the token.

ON THE METAL (the Qwen, 24./25.12.2026): the same question about a list of 240 numbers, once with the list out of the cache and once computed whole. Out of the cache 13 of 28 answers were wrong, computed whole
none; with a list one line shorter none either way. The prompt before had been 3 392 tokens long, 53 x 64: its state after 3 392 tokens lay under the first 3 328, and the next question read 64 tokens twice.

Pair keys (a tree under a drafter) name a token by itself and the one behind it. Behind a prompt's last token there is none yet, so the key of a whole prompt is a token short, and with pages of 64 the
last page falls off it: the Qwen's state lies a page too early, the Mistral's (pages of one token) a token. It takes a prompt whose new part is a whole number of 64 tokens -- one in 64 -- for only then is the state
that is kept the one behind the last token. The end of an ANSWER has been checked since 11/08 (``mamba_state_len``), a prompt's was not.

Real here: the tree by its own constructor over its pools, the requests, the scheduler's batch, which decides what a pass keeps (``prepare_for_extend``), the filing at the
prompt's end and at the answer's, the next question's match. Of the model there is only this: which slot holds the state behind how many tokens."""
from __future__ import annotations

import os
import sys
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.managers.schedule_batch import Req, ScheduleBatch  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as urc  # noqa: E402
from flliper.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator  # noqa: E402
from flliper.srt.mem_cache.cache_init_params import CacheInitParams  # noqa: E402
from flliper.srt.mem_cache.common import maybe_cache_unfinished_req, release_kv_cache  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.srt.server_args import ServerArgs, set_global_server_args_for_scheduler  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

from test_formhp_ankerlimit_1110 import _d_env  # noqa: E402
from test_unified_radix_cache_unittest import CacheConfig, build_fixture  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

GRID = 64                                        # a state is kept at every 64th token of a pass
PAGES = pytest.mark.parametrize("page", [1, 64], ids=["pages of one token (Mistral)", "pages of 64 (Qwen)"])


class Server:
    def __init__(self, monkeypatch, page):
        monkeypatch.setattr(urc, "_PDFLIP_END_ANCHOR", False)
        _d_env(monkeypatch)
        parts = (ComponentType.FULL, ComponentType.MAMBA)
        self.tree, self.alloc, self.pool = build_fixture(CacheConfig(components=parts, enable_mamba_extra_buffer=True, is_eagle=True, page_size=page, mamba_cache_size=600, kv_size=32768, max_context_len=1024))
        a = ServerArgs(model_path="dummy", page_size=page)                            # (as the operation: a state of every pass is kept in a slot of the request's own pair and goes to the tree)
        a._mamba_cache_chunk_size, a.mamba_radix_cache_strategy, a.device = GRID, "extra_buffer", "cpu"
        set_global_server_args_for_scheduler(a)
        if page > 1:
            kv = self.alloc.kvcache if hasattr(self.alloc, "kvcache") else self.alloc._kvcache
            self.alloc = PagedTokenToKVPoolAllocator(kv.size, page_size=page, dtype=torch.bfloat16, device="cpu", kvcache=kv, need_sort=False)
            self.tree = urc.UnifiedRadixCache(params=CacheInitParams(req_to_token_pool=self.pool, token_to_kv_pool_allocator=self.alloc, page_size=page, disable=False, tree_components=parts,
                                                                     enable_mamba_extra_buffer=True, is_eagle=True))
        assert self.tree.bigram_anchor_exact and self.tree.page_size == page
        self.page, self.read, self.n, self.next = page, {}, 0, 1000
        self.model = types.SimpleNamespace(vocab_size=1 << 20, is_encoder_decoder=False, hf_config=types.SimpleNamespace())

    def words(self, n):
        self.next += n
        return list(range(self.next - n, self.next))

    def ask(self, text, answer=1):
        """A prompt is read in one pass and answered. -> (the tokens found in the tree, how many the state that came with them has read, the text up to the answer's end)"""
        self.n += 1
        r = Req(rid=f"q{self.n}", origin_input_text="", origin_input_ids=array("q", text), sampling_params=SamplingParams(temperature=0, max_new_tokens=8))
        r.output_ids, r.swa_uuid_for_lock, r.extra_key = array("q"), None, None
        r.init_next_round_input(self.tree)
        found, src = len(r.prefix_indices), getattr(r, "mamba_cow_src_index", None)
        had = self.read[int(src.reshape(-1)[0])] if src is not None else 0
        r.cache_protected_len = found
        self.tree.inc_lock_ref(r.last_node)
        r.set_extend_range(found, len(text))
        b = ScheduleBatch.init_new([r], self.pool, self.alloc, self.tree, self.model, False, None)
        b.prepare_for_extend()
        if b.mamba_track_mask is not None and bool(b.mamba_track_mask[0]):            # the pass: the slot it keeps a state in, and behind which token (_init_track_ssm_indices: the last one, or one inside)
            n = int(b.mamba_track_seqlens[0]) - found
            self.read[int(b.mamba_track_indices[0])] = len(text) if n % GRID == 0 else found + n // GRID * GRID
        said = self.words(answer)
        r.output_ids.append(said[0])                                                  # (the first token is there when the prompt goes into the tree: SchedulerBatchResultProcessor)
        maybe_cache_unfinished_req(r, self.tree)
        for w in said[1:]:
            r.output_ids.append(w)
        total = len(text) + len(said) - 1
        have = -(-len(text) // self.page) * self.page
        if total > have:                                                              # (a decode takes a page when the last one is full)
            self.pool.write((r.req_pool_idx, slice(have, have + -(-(total - have) // self.page) * self.page)), self.alloc.alloc(-(-(total - have) // self.page) * self.page))
        r.full_untruncated_fill_ids = array("q", list(text) + said)
        r.set_extend_range(len(r.prefix_indices), total)
        r.kv_committed_len = r.kv_allocated_len = total
        r.mamba_last_track_seqlen = None                                              # (an answer of a few tokens reaches no place where a decode keeps a state)
        release_kv_cache(r, self.tree)
        return found, had, list(text) + said


@PAGES
def test_the_state_behind_a_prompt_has_read_what_its_key_says(monkeypatch, page):
    """Prompts of every length of two rounds of the grid, each with a question that goes on from it."""
    s, off, far = Server(monkeypatch, page), [], []
    for n in range(GRID + 1, 3 * GRID + 2):
        _f, _h, text = s.ask(s.words(n), answer=3)
        found, had, _t = s.ask(text + s.words(20))
        off += [(n, found, had)] if found != had else []
        far += [(n, found)] if found < (n - 1) // GRID * GRID else []
    assert not off, f"(prompt, tokens found, tokens its state has read): {off}"
    assert not far, f"(prompt, tokens found): the next question reads more of it again than behind any other prompt: {far}"


@PAGES
def test_a_conversation_goes_on_from_states_that_fit_at_every_turn(monkeypatch, page):
    """Turns whose new part is now and then a whole number of 64 tokens, from wherever the turn before ended."""
    s, off = Server(monkeypatch, page), []
    _f, _h, text = s.ask(s.words(100), answer=5)
    for k in range(1, 10):
        found, had, _t = s.ask(list(text))                                            # (what the tree gives for this text: the new part is counted from there)
        text += s.words(found + (1 + k % 2) * GRID - len(text) if k % 3 else 37)
        found, had, text = s.ask(text, answer=1 + k % 4)
        off += [(k, found, had)] if found != had else []
    assert not off, f"(turn, tokens found, tokens its state has read): {off}"


@PAGES
def test_the_same_question_again_finds_a_state_that_fits(monkeypatch, page):
    s = Server(monkeypatch, page)
    for n in (2 * GRID, 2 * GRID + 1, 3 * GRID - 1, 3 * GRID):
        text = s.words(n)
        s.ask(text)
        found, had, _t = s.ask(text)
        assert found == had and found < n, (n, found, had)
