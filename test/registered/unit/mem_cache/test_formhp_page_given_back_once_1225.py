# SPDX-License-Identifier: Apache-2.0
"""experts-1225: a finished request gives every page back once, wherever its last state lies, and a prompt is cut at whole pages.

A pass may be as wide as the memory allows, and that width can be taken over from the end of another prompt: no number of pages. The states a pass keeps are counted from its first token, so behind a piece that
ended 16 tokens into a page the prompt's last state lies 16 tokens into another. The tree keeps whole pages; it gave the rows behind the state back and then the ones between the last whole page and the state --
both of them name the page the state lies in. A page that is free twice goes to two requests.

Real here: the tree by its own constructor over its pools, the paged allocator, the requests, the scheduler's batch, the adder that cuts the pieces, the stash between two of them, the release at the end. Of the
model there is only this: which slot holds the state behind how many tokens."""
from __future__ import annotations

import os
import random
import sys
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pool_rebuild as R  # noqa: E402
from flliper.srt.managers.schedule_batch import Req, ScheduleBatch  # noqa: E402
from flliper.srt.managers.schedule_policy import PrefillAdder  # noqa: E402
from flliper.srt.mem_cache.allocator import free_trail as FT  # noqa: E402
from flliper.srt.mem_cache.common import maybe_cache_unfinished_req, release_kv_cache  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

from test_formhp_state_under_its_text_1225 import GRID, Server  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
P = 64
CLEAN = ([], [], [])


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(FT.ENV, raising=False)
    FT.reset_for_tests(), R.reset_for_tests()
    yield
    FT.reset_for_tests(), R.reset_for_tests()


def at(*ends):
    """The pieces end exactly there."""
    return lambda _s, _r, i, text: ends[i] if i < len(ends) else len(text)


def by_the_adder(*widths):
    """The pieces as the server cuts them: every pass has a budget of rows, whatever number that is."""
    rest = list(widths)

    def cut(s, r, _i, text):
        for _ in range(100):
            a = PrefillAdder(page_size=s.page, tree_cache=s.tree, token_to_kv_pool_allocator=s.alloc, running_batch=ScheduleBatch(reqs=[], batch_is_full=False), new_token_ratio=1.0,
                             rem_input_tokens=1 << 20, rem_chunk_tokens=rest.pop(0) if rest else 1 << 20, num_mixed_decode_tokens=0, priority_scheduling_preemption_threshold=0)
            a.add_chunked_req(r)
            if r.extend_range.end > r.extend_range.start:
                return r.extend_range.end
            assert r not in a.can_run_list                                               # (a budget below a page: the piece waits for the next pass)
        raise AssertionError("no piece in a hundred passes")

    return cut


def read(s, text, cut, *, answer=1, grouped=False):
    """A prompt is read in pieces and answered. -> (tokens found in the tree, tokens the state that came with them has read, the ends of its pieces, the text with its answer)"""
    s.n += 1
    r = Req(rid=f"p{s.n}", origin_input_text="", origin_input_ids=array("q", text), sampling_params=SamplingParams(temperature=0, max_new_tokens=64))
    r.output_ids, r.swa_uuid_for_lock, r.extra_key = array("q"), None, None
    r.init_next_round_input(s.tree)
    found, src, ends = len(r.prefix_indices), getattr(r, "mamba_cow_src_index", None), []
    had = s.read[int(src.reshape(-1)[0])] if src is not None else 0
    r.cache_protected_len = found
    s.tree.inc_lock_ref(r.last_node)
    while True:
        begin, end = len(r.prefix_indices), int(cut(s, r, len(ends), text))
        assert begin < end <= len(text), (begin, end)
        r.set_extend_range(begin, end)
        b = ScheduleBatch.init_new([r], s.pool, s.alloc, s.tree, s.model, False, r if end < len(text) else None)
        b.prepare_for_extend()
        if b.mamba_track_mask is not None and bool(b.mamba_track_mask[0]):              # the pass: which slot it keeps a state in, and behind which token (counted from ITS first one)
            n = int(b.mamba_track_seqlens[0]) - begin
            s.read[int(b.mamba_track_indices[0])] = end if n % GRID == 0 else begin + n // GRID * GRID
        ends.append(end)
        if end == len(text):
            break
        maybe_cache_unfinished_req(r, s.tree, chunked=True)                              # (Scheduler.stash_chunked_request)
    said = s.words(answer)
    r.output_ids.append(said[0])
    if answer > 1:
        maybe_cache_unfinished_req(r, s.tree)
        r.output_ids.extend(said[1:])
        total, have = len(text) + answer - 1, -(-len(text) // s.page) * s.page
        last, more = int(s.pool.req_to_token[r.req_pool_idx, len(text) - 1]), min(total, have) - len(text)
        if more > 0:                                                                     # (a decode goes on in the prompt's last page and takes a new one when that is full)
            s.pool.write((r.req_pool_idx, slice(len(text), len(text) + more)), torch.arange(last + 1, last + 1 + more))
        if total > have:
            n = -(-(total - have) // s.page) * s.page
            s.pool.write((r.req_pool_idx, slice(have, have + n)), s.alloc.alloc(n))
        r.full_untruncated_fill_ids = array("q", list(text) + said)
        r.set_extend_range(len(r.prefix_indices), total)
        r.kv_committed_len = r.kv_allocated_len = total
        r.mamba_last_track_seqlen = None
    if grouped:
        s.alloc.free_group_begin()
    release_kv_cache(r, s.tree)                                                          # (its first token was its last: SchedulerBatchResultProcessor gives back without a group)
    if grouped:
        s.alloc.free_group_end()
    return found, had, ends, list(text) + said


def books(s):
    """-> (pages twice on the free list, pages free AND in the tree, pages nobody has)"""
    ids, n = torch.unique(torch.cat((s.alloc.free_pages, s.alloc.release_pages)), return_counts=True)
    held = FT.tree_rows(s.tree)
    tree, mine = set((held // s.page).tolist()) if held is not None else set(), set(ids.tolist())
    return ids[n > 1].tolist(), sorted(mine & tree), sorted(set(range(1, s.alloc.size // s.page + 1)) - mine - tree)


# ---------------------------------------------------------------------------------------------------------------------------------- the tree
def test_a_state_that_lies_inside_a_page(monkeypatch, caplog):
    """Three pieces: the second ends 16 tokens into a page, the last state lies 16 tokens into another."""
    s = Server(monkeypatch, P)
    with caplog.at_level("WARNING"):
        found, _had, ends, text = read(s, s.words(771), at(320, 528))
    assert (found, ends) == (0, [320, 528, 771]) and books(s) == CLEAN
    line = [m.getMessage() for m in caplog.records if "FORMHP-SPLIT-PAGE" in m.getMessage()]
    assert len(line) == 2 and "rid=p1 keeps 528 of the 528 tokens read, 16 into a page of 64" in line[0] and "began at token 320 (0 into a page), the prompt has 771 tokens, the answer 0" in line[0]
    assert "rid=p1 keeps 720 of the 771 tokens read, 16 into a page of 64" in line[1] and "began at token 528 (16 into a page), the prompt has 771 tokens, the answer 1" in line[1]
    everything = s.alloc.alloc(s.alloc.available_size())
    assert everything.numel() == torch.unique(everything).numel()                       # nobody shares a page
    s.alloc.free(everything)
    found, had, _e, _t = read(s, text + s.words(40), at())                              # ... and who goes on from it starts from a state that has read what its key says
    assert found == had == 512 and books(s) == CLEAN


@pytest.mark.parametrize("grouped", [False, True], ids=["given back at once", "given back as a group"])
@pytest.mark.parametrize("answer", [1, 2, 60])
def test_every_page_goes_back_once_wherever_a_piece_ends(monkeypatch, answer, grouped):
    s, off = Server(monkeypatch, P), []
    for a in range(4, 200, 12):                                                          # (the compressed attention wants pieces of whole fours)
        for rest in (1, 40, 63, 64, 65, 130):
            read(s, s.words(a + rest), at(a), answer=answer, grouped=grouped)
            off += [(a, rest, books(s))] if books(s) != CLEAN else []
            if off:
                break
    assert not off, f"(first piece, the rest, (pages twice, pages of the tree, lost pages)): {off[:3]}"


def test_an_ordinary_end_says_nothing(monkeypatch, caplog):
    s = Server(monkeypatch, P)
    with caplog.at_level("WARNING"):
        for n in (65, 128, 129, 300, 449):
            _f, _h, _e, text = read(s, s.words(n), at(*range(P, n - 1, 2 * P)), answer=3)
            read(s, text + s.words(30), at())
    assert "FORMHP-SPLIT-PAGE" not in caplog.text and books(s) == CLEAN


def test_pages_of_one_token_know_no_inside(monkeypatch, caplog):
    """The Nano and the 422B: a page is a token."""
    s = Server(monkeypatch, 1)
    with caplog.at_level("WARNING"):
        read(s, s.words(771), at(320, 529))
    assert books(s) == CLEAN and "FORMHP-SPLIT-PAGE" not in caplog.text


# ---------------------------------------------------------------------------------------------------------------------------------- the adder
def test_a_piece_ends_with_a_page_whatever_the_budget_is(monkeypatch, caplog):
    """Prompts of every length and passes of every width, three hundred times over one tree that has to let go of old ones: whoever sets the width (the free memory, short questions in the same pass, the end of
    another prompt), only a prompt's last piece ends inside a page. The state a prompt leaves lies under its key, every page has one owner."""
    s, g = Server(monkeypatch, P), random.Random(1225)
    texts = []
    with caplog.at_level("WARNING"):
        for k in range(300):
            begin = g.choice(texts)[: g.randrange(P, 700)] if texts and g.random() < 0.5 else []
            text = begin + s.words(g.randrange(2, 1000 - len(begin)))
            found, had, ends, said = read(s, text, by_the_adder(*(g.randrange(1, 420) for _ in range(40))), answer=g.choice((1, 1, 2, 9)))
            assert found == had, (k, found, had)
            assert all(e % P == 0 for e in ends[:-1]), (k, ends)
            assert books(s) == CLEAN, (k, ends, books(s))
            texts = (texts + [said])[-12:]
    assert "FORMHP-SPLIT-PAGE" not in caplog.text


# ---------------------------------------------------------------------------------------------------------------------------------- the trail
def test_the_finding_names_both_calls_that_gave_a_page_back(monkeypatch):
    """The allocator of pages kept no record: a finding said "the last 0" and drew a conclusion from it."""
    s = Server(monkeypatch, P)
    row = s.alloc.alloc(3 * P)
    table = row.clone()

    def cut_off():
        s.alloc.free(table[100:])

    def the_tail():
        s.alloc.free(table[64:100])

    cut_off(), the_tail()
    table.fill_(0)                                                                       # (the caller's rows were a view: another request has them by now)
    line = FT.diagnose(s.alloc, tree=s.tree)
    assert line is not None and "1 slot id(s) sit in the free lists TWICE" in line and f"[{int(row[64]) // P}]" in line
    assert "cut_off" in line and "the_tail" in line and "2 of the last 2" in line and "not free()" not in line
    assert books(s)[0] == [] and R.closed()


def test_a_page_of_the_tree_on_the_free_list_is_found(monkeypatch):
    s = Server(monkeypatch, P)
    read(s, s.words(200), at())
    mine = FT.tree_rows(s.tree)
    assert FT.tree_owned_free(s.alloc, s.tree).numel() == 0 and mine.numel() == 192
    s.alloc.free(mine[130:140])
    line = FT.diagnose(s.alloc, tree=s.tree)
    assert "1 page id(s) the TREE holds sit in the free lists too" in line and R.closed() and books(s) == CLEAN


def test_without_a_record_nothing_is_claimed(monkeypatch):
    monkeypatch.setenv(FT.ENV, "0")
    s = Server(monkeypatch, P)
    row = s.alloc.alloc(P)
    s.alloc.free(row), s.alloc.free(row)
    line = FT.diagnose(s.alloc, tree=s.tree)
    assert "no free() call is on record here" in line and "not free()" not in line
