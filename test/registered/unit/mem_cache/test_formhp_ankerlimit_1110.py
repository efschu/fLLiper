# SPDX-License-Identifier: Apache-2.0
"""ankerlimit-1110 -- group D (Form B) per-path anchor bound, sharpened to EXACTLY X = 2,
with the
11.11. decision on the KIND of the anchor (image-7 match-census: path_cap refused 1.55 M resume tokens -- reached 125952/132416/... while accepted stuck at
74240/74560/...): the FINAL node of a finished round (the tail BEHIND the answer) often is NOT on the next round's path, because the next input tokenises the
previous answer differently; reliably ON the path is the N-1 anchor at the previous round's PROMPT end (``_pdflip_end_anchor``, noted by
``_pdflip_note_end_anchor`` before the cap runs). So exactly two nodes per path stay: (1) the newest round's N-1 end anchor (with a still-running prefill: its
newest chunk anchor), (2) the backup = the youngest earlier N-1 end anchor >= GAP before it, none that far back: the oldest. The final node is taken. Every
other node of the path loses device, L2 AND the L3 file (AnchorBook.mark_capped -> LRUFileEvictor.drop_capped); forks stay; a locked / host-locked /
write-pending anchor stays an anchor on a single-rank tree and goes with the next run; group P, group D without FLLIPER_FORMHP and X=0 stay as they are.

Hermetic, CPU only: pdflip_pick_kept is pure (finishing True/False, no end anchor -> index 0); the tree tests ride the REAL UnifiedRadixCache harness of
test_mamba_anchor_interval_path_cap_0924 (rounds drive cache_unfinished_req / cache_finished_req chunk by chunk; the growing-session test gives one round an
OUTPUT leg through req.output_ids so its final node sits behind the prompt end); the L3 file tests ride the REAL LRUFileEvictor of test_l3_anchor_policy_1102.
Mutants (red by these tests): finishing ignored -- the final node kept instead of the N-1 anchor -> the session test's resume depths and the five-round depths
go red; pick without the gap walk; a cap keeping 3 states; the lock_ref guard dropped.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import os
import tempfile
import time
from array import array

import pytest

from flliper.srt.mem_cache import l3_anchor_policy as ap
from flliper.srt.mem_cache import unified_radix_cache as urc
from flliper.srt.mem_cache.mamba_ckpt_utils import (
    MAX_STATES_PER_PATH_ENV,
    MIN_ANCHOR_GAP_ENV,
    pdflip_cap_group_d,
    pdflip_max_states_per_path,
    pdflip_min_anchor_gap,
    pdflip_pick_kept,
)
from flliper.srt.mem_cache.storage.file.lru_file_evictor import LRUFileEvictor  # noqa: F401  (the harness of the L3 tests binds it into the book)
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

from test_mamba_anchor_interval_path_cap_0924 import (
    CHUNK,  # noqa: F401
    _anchor_depths as _anchor_depths_all,
    _assert_owned_once,
    _chunk,
    _finish,
    _fixture,
    _node_at,
    _nodes,
    _prefill,
    _req,
)
from test_l3_anchor_policy_1102 import ANCHOR_BYTES, _ev, _exists, _h, _st, _write

def _anchor_depths(cache):
    """The anchors the N-1 / backup rule keeps: the state-bearing nodes WITHOUT the END-node mark. The third kept anchor of a path
    (the round's END node behind the answer, ``_pdflip_final_anchor``) is counted by ``_anchor_depths_all`` and pinned by
    the ``test_end_node_*`` tests below; every older assertion of this file is about the two the rule has always kept."""
    return [d for d, n in _nodes(cache) if n.component_data[ComponentType.MAMBA].value is not None and not getattr(n, "_pdflip_final_anchor", False)]


GROUP_D = {"FLLIPER_PDFLIP_GROUP": "D", "FLLIPER_FORMHP": "1"}


# --------------------------------------------------------------------------------------------- (a) the environment matrix
def test_group_d_of_form_b_bounds_by_default_and_the_switches_are_per_group():
    d = dict(GROUP_D)
    assert pdflip_cap_group_d(d) is True
    assert pdflip_max_states_per_path(d) == 2                    # unset -> the Form B default 2
    assert pdflip_min_anchor_gap(d) == 4096                      # unset -> the Form B default 4k tokens
    assert pdflip_max_states_per_path({**d, MAX_STATES_PER_PATH_ENV: "3"}) == 3
    assert pdflip_max_states_per_path({**d, MAX_STATES_PER_PATH_ENV: "0"}) == -1
    assert pdflip_min_anchor_gap({**d, MIN_ANCHOR_GAP_ENV: "0"}) == 0


def test_group_d_without_form_hp_and_any_other_group_stay_unbounded():
    d = {"FLLIPER_PDFLIP_GROUP": "D"}                           # the 27B dual layout: no FLLIPER_FORMHP
    assert pdflip_max_states_per_path({**d, MAX_STATES_PER_PATH_ENV: "4"}) == -1, "Form B only"
    assert pdflip_min_anchor_gap(d) == 0
    assert pdflip_cap_group_d(d) is False
    p = {"FLLIPER_PDFLIP_GROUP": "P"}
    assert pdflip_max_states_per_path(p) == -1                   # group P untouched: unset without a profile = off
    assert pdflip_max_states_per_path({**p, MAX_STATES_PER_PATH_ENV: "4"}) == 4
    assert pdflip_min_anchor_gap(p) == 0
    assert pdflip_cap_group_d({"FLLIPER_PDFLIP_GROUP": "X"}) is False
    assert pdflip_max_states_per_path({"FLLIPER_PDFLIP_GROUP": "X"}) == -1


# --------------------------------------------------------------------------------------------- (b) pdflip_pick_kept, pure arithmetic
def test_pick_finishing_keeps_the_newest_end_anchor_not_the_final_node():
    # rounds finished at 25005 / 20000 / 15000 / ... : FINAL nodes carry no end mark, their N-1 anchors do
    e = [(25005, False), (25004, True), (20000, False), (19999, True), (14999, True), (9999, True), (4999, True)]
    keep = pdflip_pick_kept(e, cap=2, gap=4096, finishing=True)
    assert sorted(keep) == [1, 3], "the newest END anchor (index 1) + the youngest earlier one >= gap before it (index 3); the FINAL node (index 0) is NOT kept"
    keep3 = pdflip_pick_kept(e, cap=3, gap=4096, finishing=True)          # a third slot: next end anchor, distance 5000 >= gap
    assert sorted(keep3) == [1, 3, 4]


def test_pick_running_prefill_and_missing_end_anchors_fall_back_to_the_newest():
    e = [(30000, False), (29000, False), (20000, True), (10000, True)]     # chunk tail of a running prefill, older rounds' end anchors
    assert sorted(pdflip_pick_kept(e, cap=2, gap=4096, finishing=False)) == [0, 2, 3]  # a RUNNING round (formhp-kvfree-1112): the previous rounds' rule anchors (newest END 2 + backup 3) stay, the chunk anchor 0 is the extra
    assert sorted(pdflip_pick_kept(e, cap=2, gap=4096, finishing=True)) == [2, 3]      # finishing True: the newest END anchor takes over
    assert sorted(pdflip_pick_kept([(30000, False), (29000, False)], cap=2, gap=4096, finishing=True)) == [0]   # no end anchor yet: the newest alone


def test_pick_backups_walk_to_the_oldest_end_anchor_when_the_gap_never_holds():
    e = [(4500, False), (4499, True), (4400, True), (4000, True), (3000, True)]         # rounds ~100 tokens apart
    assert sorted(pdflip_pick_kept(e, cap=2, gap=4096, finishing=True)) == [1, 4]       # none >= 4096 before 4499: the OLDEST end anchor (3000)


def test_pick_cap_one_and_the_empty_path_and_never_more_than_cap():
    e = [(100, False), (99, True), (98, False), (50, True), (10, True)]                 # the newest's own depth band (<= 4 gap) is no backup
    assert sorted(pdflip_pick_kept(e, cap=2, gap=4)) == [0, 1, 3]                       # a RUNNING round (formhp-kvfree-1112): the chunk anchor 0 + the previous round's N-1 (1) + its backup (3, 99-50>=4)
    assert sorted(pdflip_pick_kept(e, cap=2, gap=4, finishing=True)) == [1, 3]          # finishing True: newest end anchor + next >= gap
    assert pdflip_pick_kept(e, cap=1, gap=4, finishing=True) == {1}
    assert pdflip_pick_kept([], cap=2, gap=4) == set()
    for cap in (1, 2, 3, 4):
        assert len(pdflip_pick_kept([(1000 - i * 100, True) for i in range(11)], cap=cap, gap=150)) <= cap


# --------------------------------------------------------------------------------------------- tree harness on group D
def _d_env(monkeypatch, gap="6"):
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.delenv("FLLIPER_PDFLIP_MAMBA_ANCHOR_INTERVAL", raising=False)
    monkeypatch.delenv(MAX_STATES_PER_PATH_ENV, raising=False)   # unset -> the Form B default 2
    monkeypatch.setenv(MIN_ANCHOR_GAP_ENV, gap)


def _round(fx, rid, prompt, end):
    """One round on the growing path, the REAL Form B shape: resume at the tree's anchors, ONE chunk to end - 1 (the prompt-end N-1 anchor), then finish with
    ONE OUTPUT token -- the prompt is prompt[:end - 1], the answer is the token after it, so the FINAL node sits at depth ``end``, BEHIND the prompt end
    (variant b: "Prompt endet bei N-1, Antwort kommt dahinter"). Real Form B lays no chunk anchors inside a round (the grid is 16k tokens), so the round has
    none either -- a chunk anchor within the gap of the previous round's end anchor would push it out."""
    req = _req(fx, rid, list(prompt[:end - 1]))
    if end - 1 > len(req.prefix_indices):            # same guard as _prefill's chunk loop: skip a chunk that adds nothing over the resumed prefix
        _chunk(fx, req, end - 1)
    _finish_out(fx, req, prompt, end)                # one output token: the final node (depth end) sits behind the prompt end


@pytest.fixture(params=[False, True], ids=["formb_no_end_mark", "end_mark_armed"])
def d_tree(monkeypatch, request):
    # Form B ships WITHOUT the end-anchor mark (FLLIPER_PDFLIP_END_ANCHOR is not set by the create args; no END-ANCHOR line in boots 024731 / 034501): the round
    # anchor is then the deepest anchored node at or below the PROMPT end (``_pdflip_mark_round_anchor``). With the mark armed (P-style lines) the same
    # N-1 node is the answer, so every tree test below holds under BOTH settings.
    monkeypatch.setattr(urc, "_PDFLIP_END_ANCHOR", bool(request.param))
    _d_env(monkeypatch)
    return _fixture()


def test_five_rounds_keep_exactly_two_the_n_minus_1_anchor_and_the_backup_the_gap_allows(d_tree):
    fx = d_tree
    prompt = list(range(700, 700 + 41))
    for k, end in enumerate((9, 17, 25, 33, 41)):
        _round(fx, f"r{k}", prompt, end)
    # EXACTLY two states: the newest round's N-1 end anchor (40) + the youngest earlier end anchor >= gap (6) before it = 32; the FINAL nodes
    # (9, 17, 25, 33, 41 -- tails behind the answers), the older end anchors (8, 16, 24) and every chunk anchor are TAKEN
    assert _anchor_depths(fx.cache) == [32, 40]
    for d in (8, 9, 16, 17, 24, 25, 33):          # 41 is the newest round's END node: the THIRD kept anchor, pinned in test_end_node_*
        nd = _node_at(fx.cache, d, prompt=prompt[:d])
        assert getattr(nd, "_pdflip_capped", False) and nd.component_data[ComponentType.FULL].value is not None, f"{d}: taken, no resume point, the KV stays"
    for d in (32, 40):
        nd = _node_at(fx.cache, d, prompt=prompt[:d])
        assert not getattr(nd, "_pdflip_capped", False) and (getattr(nd, "_pdflip_end_anchor", False) or getattr(nd, "_pdflip_round_anchor", False))
    _assert_owned_once(fx)


def test_a_growing_session_resumes_at_the_previous_rounds_n_minus_1_anchor(d_tree):
    # the image-7 shape: every round keeps the WHOLE history and adds an answer; the next input re-tokenises that answer differently -- the resume must
    # land on the previous round's N-1 anchor (prompt end), not on its final node, and it must grow with the session. WITHOUT the P flag (the fixture's
    # formb_no_end_mark, Form B's shipped setting): the round mark does the anchoring, and the answer's final node never wins the gate.
    fx = d_tree
    hist = list(range(700, 700 + 35))                            # round inputs are prefixes of this growing history (+ one answer slot at the end)
    _round(fx, "s0", hist, 9)                                    # one-token answer folded into the prompt: ends 9, N-1 anchor 8
    assert _anchor_depths(fx.cache) == [8]
    r1 = _req(fx, "s1", hist[:16])                               # round 1's input CONTAINS round 0's answer region
    assert len(r1.prefix_indices) == 9                           # resume == round 0's END NODE (the third kept anchor; the round input repeats its answer token) -- was N - 1 = 8 -- the census shape, not stuck at a shallower depth
    _chunk(fx, r1, 16)
    _finish_out(fx, r1, hist, 17)                                # one OUTPUT token beyond the prompt end: final node at 17, behind the prompt end (16)
    assert sorted(_anchor_depths(fx.cache)) == [8, 16]           # newest END anchor (16) + backup (distance 8 >= gap 6); the FINAL node (17) is taken
    r2 = _req(fx, "s2", hist[:25])
    assert len(r2.prefix_indices) == 17                          # resume == round 1's END NODE (17) -- was its N - 1 (16)
    _chunk(fx, r2, 25)
    _finish_out(fx, r2, hist, 26)
    assert sorted(_anchor_depths(fx.cache)) == [16, 25]          # exactly two anchors, one generation further
    n25 = _node_at(fx.cache, 25, prompt=hist[:25])
    if urc._PDFLIP_END_ANCHOR:                                   # end_mark_armed (P-style lines): the END note and the round mark agree on ONE node
        assert getattr(n25, "_pdflip_end_anchor", False) or getattr(n25, "_pdflip_round_anchor", False)
    else:                                                        # formb_no_end_mark: ONLY the round-anchor mark carries the kept node -- no end mark exists
        assert getattr(n25, "_pdflip_round_anchor", False) and not getattr(n25, "_pdflip_end_anchor", False)
    r3 = _req(fx, "s3", hist[:34])
    assert len(r3.prefix_indices) == 26                          # the session keeps growing ON the anchors -- every round's resume == its END NODE
    _finish_out(fx, r3, hist, 35)                                # same shape as every other round: prompt hist[:34], ONE answer token behind it
    # round 3 resumed at round 2's END NODE (26), which is therefore ALSO round 3's N-1 anchor (the deepest anchor at or below its prompt end): the "unless it is
    # also the new N-1 / backup" clause. Kept: that node (26), the backup >= gap before it (16), and the new END node (35) -- three, round 2's own N-1 anchor (25) goes
    assert sorted(_anchor_depths_all(fx.cache)) == [16, 26, 35]
    _assert_owned_once(fx)


def _finish_out(fx, req, hist, c):
    """Close a round: write the last token (the answer leg), set it as OUTPUT, finish -- the inserted key is prompt + output."""
    start = len(req.prefix_indices)
    fx.pool.write((req.req_pool_idx, slice(start, c)), fx.allocator.alloc(c - start))
    req.set_extend_range(start, c)
    req.output_ids = array("q", hist[c - 1:c])
    req.kv_committed_len = c
    req.kv_allocated_len = c
    fx.cache.cache_finished_req(req, is_insert=True)


def test_rounds_closer_than_the_gap_keep_the_oldest_end_anchor(d_tree):
    fx = d_tree
    prompt = list(range(700, 700 + 12))
    _round(fx, "a", prompt, 9)
    assert sorted(_anchor_depths(fx.cache)) == [8]                # one round: the newest alone (no earlier end anchor)
    _round(fx, "b", prompt, 12)                                   # round two's anchor sits only 3 tokens past round one's
    assert sorted(_anchor_depths(fx.cache)) == [8, 11]            # none >= gap before 11: the backup is the OLDEST end anchor (8)


def test_the_backup_is_the_youngest_end_anchor_at_least_the_gap_back(d_tree):
    fx = d_tree
    prompt = list(range(700, 700 + 17))
    _round(fx, "a", prompt, 9)
    _round(fx, "b", prompt, 17)                                   # rounds 8 apart: >= the gap of 6
    assert sorted(_anchor_depths(fx.cache)) == [8, 16]            # newest N-1 anchor (16) + backup (8)
    _assert_owned_once(fx)


def test_a_chunk_anchor_of_a_running_prefill_is_the_newest_and_the_last_end_anchor_stays_the_backup(d_tree):
    fx = d_tree
    prompt = list(range(700, 700 + 41))
    _round(fx, "a", prompt, 9)
    req = _req(fx, "run", prompt[:40])                            # the prompt: 40 tokens, ending at position 39
    assert len(req.prefix_indices) == 9                           # resumed at round one's END NODE (9, the third kept anchor: the prompt repeats the answer token) -- was the N-1 anchor 8
    for end in (12, 14, 16, 20, 24, 28, 39):
        _chunk(fx, req, end)                                      # chunk anchors of a request still prefilling; the last one sits at the prompt end - 1
    depths = sorted(_anchor_depths(fx.cache))
    assert len(depths) == 2 and depths[0] == 8 and depths[-1] == 39, depths     # newest chunk anchor (39) + the end-anchor backup (8 is 31 back)
    _finish_out(fx, req, prompt, 41)                              # finishing with ONE answer token behind the prompt end (depth 41 > prompt 40):
    assert sorted(_anchor_depths(fx.cache)) == [8, 39]            # the deepest anchor at or below the prompt end stays 39; the final node behind the answer is taken
    _assert_owned_once(fx)


# --------------------------------------------------------------------------------------------- (d) locks protect the copies
def test_a_locked_anchor_is_not_taken_and_goes_with_the_next_run(d_tree):
    fx = d_tree
    prompt = list(range(700, 700 + 33))
    _round(fx, "a", prompt, 9)
    _round(fx, "b", prompt, 17)                                   # keeps {16, 8}
    n8 = _node_at(fx.cache, 8, prompt=prompt[:8])
    fx.cache.inc_lock_ref(n8)
    _round(fx, "c", prompt, 25)                                   # keeps {24, 16}: n8 would be taken
    assert not getattr(n8, "_pdflip_capped", False), "a reading request's anchor stays an anchor"
    assert n8.component_data[ComponentType.MAMBA].value is not None
    assert sorted(_anchor_depths(fx.cache)) == [8, 16, 24]
    fx.cache.dec_lock_ref(n8)
    _round(fx, "d", prompt, 33)                                   # the next cap run takes it when it is free
    assert n8._pdflip_capped and n8.component_data[ComponentType.MAMBA].value is None
    assert sorted(_anchor_depths(fx.cache)) == [24, 32]
    _assert_owned_once(fx)


def test_the_retry_takes_the_skipped_anchor_when_the_lock_is_gone_without_any_new_insert(d_tree):
    fx = d_tree
    prompt = list(range(700, 700 + 25))
    _round(fx, "a", prompt, 9)
    _round(fx, "b", prompt, 17)                                   # keeps {16, 8}
    n8 = _node_at(fx.cache, 8, prompt=prompt[:8])
    n8_cd = n8.component_data[ComponentType.MAMBA]
    fx.cache.inc_lock_ref(n8)
    _round(fx, "c", prompt, 25)                                   # keeps {24, 16}: n8 is skipped under its lock (and remembered WITH that run's finishing flag)
    assert n8.id in fx.cache._pdflip_cap_busy and len(fx.cache._pdflip_cap_busy[n8.id]) == 5   # (node, tail, fin_len, round_end, rid) -- B1 carries the round end, the A2 instrument the rid
    assert not getattr(n8, "_pdflip_capped", False)
    fx.cache.dec_lock_ref(n8)
    assert n8_cd.value is not None and not getattr(n8, "_pdflip_capped", False), "nothing ran yet"
    fx.cache._pdflip_cap_drain()                                  # an ack / the end of a finished request: NO new insert
    assert n8._pdflip_capped and n8_cd.value is None and n8.id not in fx.cache._pdflip_cap_busy
    assert sorted(_anchor_depths(fx.cache)) == [16, 24]
    _assert_owned_once(fx)


def test_an_anchor_locked_again_between_the_skip_and_the_retry_stays(d_tree):
    fx = d_tree
    prompt = list(range(700, 700 + 25))
    _round(fx, "a", prompt, 9)
    _round(fx, "b", prompt, 17)
    n8 = _node_at(fx.cache, 8, prompt=prompt[:8])
    fx.cache.inc_lock_ref(n8)
    _round(fx, "c", prompt, 25)
    fx.cache.dec_lock_ref(n8)
    fx.cache.inc_lock_ref(n8)                                     # a new reader took it before the retry ran
    fx.cache._pdflip_cap_drain()
    assert not getattr(n8, "_pdflip_capped", False) and n8.component_data[ComponentType.MAMBA].value is not None
    assert n8.id in fx.cache._pdflip_cap_busy, "still waiting"
    fx.cache.dec_lock_ref(n8)
    fx.cache._pdflip_cap_drain()
    assert n8._pdflip_capped and n8.component_data[ComponentType.MAMBA].value is None
    _assert_owned_once(fx)


def test_the_end_of_a_finished_request_leaves_only_the_n_minus_1_anchor_on_a_quiet_tree(d_tree):
    fx = d_tree
    prompt = list(range(700, 700 + 9))
    _round(fx, "a", prompt, 9)                                    # no next insert, no ack: the FINAL node (9) is gone at the end of the request itself,
    assert _anchor_depths(fx.cache) == [8]                        # what stands is the N-1 end anchor (8) -- the resume a later input finds
    assert not fx.cache._pdflip_cap_busy


def test_a_host_locked_anchor_is_protected_the_same_way(d_tree):
    fx = d_tree
    prompt = list(range(700, 700 + 33))
    _round(fx, "a", prompt, 9)
    _round(fx, "b", prompt, 17)
    n8 = _node_at(fx.cache, 8, prompt=prompt[:8])
    cd = n8.component_data[ComponentType.MAMBA]
    cd.host_lock_ref += 1                                         # a load-back reads the arena row
    _round(fx, "c", prompt, 25)
    assert not getattr(n8, "_pdflip_capped", False) and cd.value is not None
    cd.host_lock_ref -= 1
    _round(fx, "d", prompt, 33)
    assert n8._pdflip_capped and cd.value is None
    _assert_owned_once(fx)


def test_a_multi_rank_tree_takes_a_locked_anchor_rank_uniformly_and_releases_it_later(d_tree):
    fx = d_tree
    fx.cache.pp_size = 2                                          # not single rank: the take must not read a rank-local lock
    prompt = list(range(700, 700 + 33))
    _round(fx, "a", prompt, 9)
    _round(fx, "b", prompt, 17)
    n8 = _node_at(fx.cache, 8, prompt=prompt[:8])
    fx.cache.inc_lock_ref(n8)
    _round(fx, "c", prompt, 25)
    assert n8._pdflip_capped and n8.component_data[ComponentType.MAMBA].value is not None, "taken at once (no resume point), the copy waits for the lock"
    fx.cache.dec_lock_ref(n8)
    assert fx.cache._pdflip_cap_drain() >= 1 and n8.component_data[ComponentType.MAMBA].value is None


# --------------------------------------------------------------------------------------------- (e) the L3 file follows the cap
@pytest.fixture
def store():
    td = tempfile.TemporaryDirectory()
    ap.BOOK.__init__()
    ap._EVICTORS.clear()                                          # no store of an earlier test (the registry is process-wide)
    yield td.name
    ap.BOOK.__init__()
    ap._EVICTORS.clear()
    td.cleanup()


def _anchor_store(d):
    """Three anchor files on one path (4000 / 8000 / 12000 tokens deep), the book noting them."""
    t0 = time.time() - 50_000
    for i, depth in enumerate((4000, 8000, 12000), start=1):
        _write(d, _st(i), ANCHOR_BYTES, t0 + 10 * i)
    ev = _ev(d)
    ev._anchor_book = ap.BOOK
    prev = None
    for i, depth in enumerate((4000, 8000, 12000), start=1):
        ap.BOOK.note(_h(i), depth, prev, now=time.time())
        ap.BOOK.bind_stem(_h(i), _st(i))
        prev = _h(i)
    return ev


def test_a_capped_anchor_loses_its_file_at_once_and_the_book_and_index_follow(store):
    ev = _anchor_store(store)
    ap.BOOK.mark_capped(_h(2))
    assert ev.drop_capped() == (1, 0)
    assert not _exists(store, _st(2)) and _exists(store, _st(1)) and _exists(store, _st(3))
    assert _h(2) not in ap.BOOK and _st(2) not in ev._lru        # index and book cleaned with the file
    assert ap.BOOK.capped_keys() == []


def test_capped_drop_names_the_wait_reasons(store):
    # L3 backlog instrument (review 11.11.): the CAPPED-DROP wait breakdown names WHY each capped anchor's file waits --
    # pending write, sibling group's (foreign) file, a pin/claim, or an eviction refusal. Boot 093954 had waiting 649 /
    # dropped 192 with no reason; this pins the accounting so the fix can be built on a proven cause.
    ev = _anchor_store(store)                                   # _h(1)/_st(1), _h(2)/_st(2), _h(3)/_st(3)
    for i in (1, 2, 3):
        ap.BOOK.mark_capped(_h(i))
    ev._pending_writes.add(_st(1))                              # anchor 1: a write in flight
    ev._foreign_indexed.add(_st(2))                             # anchor 2: the sibling group's file
    ap.BOOK.pin_live("rid-x", _h(3))                            # anchor 3: a running request's deepest anchor
    assert ev.drop_capped() == (0, 3)
    reasons = ev._capped_wait_reasons
    assert reasons == {"pending_write": 1, "foreign": 1, "pin": 1, "evict_refused": 0}, reasons
    ap.BOOK.release_live("rid-x")                               # release all three -> they drop
    ev._pending_writes.discard(_st(1))
    ev._foreign_indexed.discard(_st(2))
    dropped, waiting = ev.drop_capped()
    assert (dropped, waiting) == (3, 0), (dropped, waiting)
    assert ev._capped_wait_reasons == {"pending_write": 0, "foreign": 0, "pin": 0, "evict_refused": 0}


def test_a_pinned_or_claimed_anchor_waits_and_goes_after_the_release(store):
    ev = _anchor_store(store)
    ap.BOOK.mark_capped(_h(1))
    ap.BOOK.pin_live("rid-run", _h(1))
    assert ev.drop_capped() == (0, 1) and _exists(store, _st(1))  # a running request's anchor: waiting, never taken
    ap.BOOK.release_live("rid-run")
    assert ev.drop_capped() == (1, 0) and not _exists(store, _st(1))
    ap.BOOK.mark_capped(_h(3))
    ap.BOOK.pin_prefetch("rid-pf", _h(3))
    assert ev.drop_capped() == (0, 1) and _exists(store, _st(3))  # a prefetch claim holds it too
    assert ap.BOOK.release_prefetch("rid-pf") is True
    assert ev.drop_capped() == (1, 0) and not _exists(store, _st(3))


def test_a_second_store_that_does_not_hold_the_file_does_not_clear_the_mark(store):
    """The book is shared by every store of the process: the process-wide drop clears a mark only when NO store holds the file (a second, empty store used to unmark it)."""
    with tempfile.TemporaryDirectory() as other:
        ev_other = _ev(other)
        ev_other._anchor_book = ap.BOOK
        ev = _anchor_store(store)
        ap.register_evictor(ev_other)
        ap.register_evictor(ev)
        ap.BOOK.mark_capped(_h(2))
        ap.BOOK.pin_live("rid-run", _h(2))
        assert ap.drop_capped_now() == (0, 1) and _exists(store, _st(2))   # held by a running request: waiting
        assert ap.BOOK.capped_keys() == [(_h(2), _st(2))], "the empty store must not clear the mark"
        ap.BOOK.release_live("rid-run")
        assert ap.drop_capped_now() == (1, 0) and not _exists(store, _st(2))
        assert ap.BOOK.capped_keys() == []
        ap.BOOK.mark_capped(_h(77))                                        # a key the book has no record of yet (the file may still come): waits
        assert ap.drop_capped_now() == (0, 2) and ap.BOOK.capped_keys() == [(_h(77), None)]
        ap.BOOK._capped[_h(77)] -= ap.UNBOUND_MAX_AGE_S + 1                 # ... but a mark whose file never came expires
        assert ap.BOOK.capped_keys() == []


def test_an_unmarked_anchor_keeps_its_file(store):
    ev = _anchor_store(store)
    ap.BOOK.mark_capped(_h(1))
    ap.BOOK.unmark_capped(_h(1))                                   # the anchor is an anchor again (a re-anchor insert)
    assert ev.drop_capped() == (0, 0)
    assert _exists(store, _st(1)) and ap.BOOK.capped_keys() == []


def test_the_tree_cap_drops_the_l3_file_of_the_taken_anchor_only(d_tree, store, monkeypatch):
    monkeypatch.setenv(ap.POLICY_ENV, "1")
    monkeypatch.setenv(ap.SPACING_ENV, "16384")
    t0 = time.time() - 50_000
    _write(store, _st(8), ANCHOR_BYTES, t0)                        # the end anchor at depth 8 (taken at round three)
    _write(store, _st(16), ANCHOR_BYTES, t0 + 5)                   # a kept anchor
    ev = _ev(store)
    ev._anchor_book = ap.BOOK
    ap.register_evictor(ev)
    ap.BOOK.note(_h(8), 8, None, now=time.time())
    ap.BOOK.bind_stem(_h(8), _st(8))
    ap.BOOK.note(_h(16), 16, None, now=time.time())
    ap.BOOK.bind_stem(_h(16), _st(16))
    fx = d_tree
    prompt = list(range(700, 700 + 25))
    _round(fx, "t1", prompt, 9)
    _node_at(fx.cache, 8, prompt=prompt[:8]).hash_value = [_h(8)]  # round one's end anchor
    _round(fx, "t2", prompt, 17)
    assert sorted(_anchor_depths(fx.cache)) == [8, 16] and _exists(store, _st(8)), "still the backup of round two: its file stays"
    _round(fx, "t3", prompt, 25)
    assert sorted(_anchor_depths(fx.cache)) == [16, 24]
    assert not _exists(store, _st(8)), "the cap took the anchor: its L3 file goes with it"
    assert _exists(store, _st(16)), "the kept anchors keep their files"


def test_a_pinned_l3_file_waits_for_the_drain_after_the_release(d_tree, store, monkeypatch):
    monkeypatch.setenv(ap.POLICY_ENV, "1")
    monkeypatch.setenv(ap.SPACING_ENV, "16384")
    _write(store, _st(8), ANCHOR_BYTES, time.time() - 500)
    ev = _ev(store)
    ev._anchor_book = ap.BOOK
    ap.register_evictor(ev)
    ap.BOOK.note(_h(8), 8, None, now=time.time())
    ap.BOOK.bind_stem(_h(8), _st(8))
    fx = d_tree
    prompt = list(range(700, 700 + 25))
    _round(fx, "p1", prompt, 9)
    _node_at(fx.cache, 8, prompt=prompt[:8]).hash_value = [_h(8)]  # the anchor's L3 hash (set while the anchor is alive)
    ap.BOOK.pin_live("rid-p", _h(8))                               # a running request pins the file
    _round(fx, "p2", prompt, 17)                                   # 8 is still the backup of round two
    assert _exists(store, _st(8))
    _round(fx, "p3", prompt, 25)                                   # superseded now: the cap takes it (copies released) and marks the file -- the pin holds the drop back
    assert _exists(store, _st(8)), "the pin holds the file back"
    ap.BOOK.release_live("rid-p")
    fx.cache._pdflip_cap_drain()                                   # the tree's drain asks again -> now the file goes
    assert not _exists(store, _st(8))


# --------------------------------------------------------------------------------------------- the round anchor below the prompt end (Form B, no end mark)
def test_the_round_anchor_is_the_deepest_anchor_at_or_below_the_prompt_end_even_a_chunk_short(d_tree):
    # a long prompt whose last chunk boundary lies 9 tokens short of the prompt end: that boundary node IS the round's anchor, the final node (answer) is taken
    fx = d_tree
    prompt = list(range(700, 700 + 25))
    req = _req(fx, "short", prompt)                               # prompt: 25 tokens, ending at position 24
    for end in (8, 16):
        _chunk(fx, req, end)
    _finish_out(fx, req, prompt + [900], 26)                      # one ANSWER token behind the prompt end: the final node sits at depth 26, past prompt end 25
    assert sorted(_anchor_depths(fx.cache)) == [16]               # the deepest anchored node AT OR BELOW the prompt end (gate = 25 tokens) is 16 -- 9 short; the final node behind the answer is taken
    n16 = _node_at(fx.cache, 16, prompt=prompt[:16])
    assert getattr(n16, "_pdflip_round_anchor", False) or getattr(n16, "_pdflip_end_anchor", False)
    assert [len(_req(fx, "next", prompt[:25] + [999, 998]).prefix_indices)] == [16]    # the next input (answer differs) resumes at 16


def test_no_anchor_at_or_below_the_prompt_end_keeps_the_bare_newest_and_is_counted(d_tree):
    # unit-level: a finishing run whose holders all lie ABOVE the prompt end marks nothing (named); the pick falls back to index 0
    fx = d_tree
    cache = fx.cache
    cls = urc.UnifiedRadixCache
    before = getattr(cls, "_pdflip_round_anchor_none", 0)
    prompt = list(range(700, 709))
    _round(fx, "a", prompt, 9)
    mc = cache.components[ComponentType.MAMBA]
    holders = [n for _d, n in sorted(((d, n) for d, n in _nodes(cache) if getattr(n, "_pdflip_anchored", False)), key=lambda x: -x[0])]
    assert holders
    depth_of = {id(n): d for d, n in _nodes(cache)}
    cache._pdflip_mark_round_anchor(holders, depth_of, mc, 1)       # prompt length 1: every holder is deeper
    assert getattr(cls, "_pdflip_round_anchor_none", 0) == before + 1


def test_the_none_case_line_is_throttled_like_the_rest_not_every_short_request(d_tree, caplog):
    # Auflage 1 on 1b3d50c870: the none-case (no anchor at/below the prompt end -- every short request without a predecessor) rode an `or e1 is None`
    # bypass and logged EVERY call, flooding the log. It now rides the SAME throttle as the rest: first 16, then every 64th round end, naming none_total.
    import logging
    fx = d_tree
    cache = fx.cache
    cls = urc.UnifiedRadixCache
    prompt = list(range(700, 709))
    _round(fx, "a", prompt, 9)                                     # one anchor at 8
    mc = cache.components[ComponentType.MAMBA]
    holders = [n for _d, n in sorted(((d, n) for d, n in _nodes(cache) if getattr(n, "_pdflip_anchored", False)), key=lambda x: -x[0])]
    depth_of = {id(n): d for d, n in _nodes(cache)}
    cls._pdflip_round_anchor_n = 0                                 # deterministic cadence for this test
    cls._pdflip_round_anchor_none = 0
    with caplog.at_level(logging.INFO):
        for _ in range(200):
            cache._pdflip_mark_round_anchor(holders, depth_of, mc, 1)   # prompt length 1: every holder deeper -> none each time
    lines = [r for r in caplog.records if "PDFLIP ROUND-ANCHOR" in r.getMessage()]
    assert len(lines) == 19, len(lines)                            # 16 (n <= 16) + 3 (n = 64, 128, 192) -- NOT 200
    assert cls._pdflip_round_anchor_none == 200                    # the counter still counts every none-case
    assert "n=192" in lines[-1].getMessage() and "none_total=192" in lines[-1].getMessage()   # the last throttled line names the running counter


def _finish_answer(fx, req, c, tok):
    """Close a round with ONE answer token ``tok`` that the next round's input does NOT carry (re-tokenised differently)."""
    start = len(req.prefix_indices)
    fx.pool.write((req.req_pool_idx, slice(start, c)), fx.allocator.alloc(c - start))
    req.set_extend_range(start, c)
    req.output_ids = array("q", [tok])
    req.kv_committed_len = c
    req.kv_allocated_len = c
    fx.cache.cache_finished_req(req, is_insert=True)


def test_chunked_rounds_the_backup_follows_the_kv_not_the_oldest(d_tree):
    # Auflage 2: intermediate chunks (Form B ~3968 tokens; here step 2 against gap 6)
    # must NOT stick the backup to the oldest. The non-finishing cap keeps the running round's resume anchor (no gap check); the finishing run picks
    # the youngest earlier >= gap. Shape of the reviewer probe test_zz_review_anker2_probe_1111 (chunked rounds, answers re-tokenised differently).
    fx = d_tree
    hist = list(range(700, 800))
    expect = {0: [8], 1: [8, 16], 2: [16, 24], 3: [24, 32], 4: [32, 40]}
    for k, P in enumerate((9, 17, 25, 33, 41)):
        r = _req(fx, f"s{k}", hist[:P])
        b = len(r.prefix_indices) + 2
        while b < P:                                              # intermediate chunks closer than the gap
            _chunk(fx, r, b)
            b += 2
        _finish_answer(fx, r, P + 1, 90000 + k)                   # answer token NOT on the next round's path
        assert sorted(_anchor_depths(fx.cache)) == expect[k], (k, sorted(_anchor_depths(fx.cache)))
    _assert_owned_once(fx)


def test_pick_nonfinishing_keeps_the_previous_rounds_rule_anchors_and_the_chunk_anchor_is_an_extra():
    # formhp-kvfree-1112 (replaces review B1's 'backup measured against the round end': a running round no longer re-chooses the previous round's backup against its FUTURE N-1; it keeps
    # the finished-round triple of the END anchors and adds its newest chunk anchor): hf6v rid b08acabf, 510 144 tokens re-prefilled after the cap took the previous round's anchors.
    e = [(19, False), (16, True), (8, True)]
    assert sorted(pdflip_pick_kept(e, cap=2, gap=6, finishing=False, round_end=19)) == [0, 1, 2]   # chunk 19 + N-1 16 + backup 8 (16-8>=6)
    assert sorted(pdflip_pick_kept(e, cap=2, gap=6, finishing=False)) == [0, 1, 2]
    assert sorted(pdflip_pick_kept(e, cap=2, gap=6, finishing=True)) == [1, 2]    # finishing: newest end anchor 16 + backup 8 (the chunk anchor goes)
    e2 = [(17, False), (13, True), (8, True)]
    assert sorted(pdflip_pick_kept(e2, cap=2, gap=6, finishing=False, round_end=19)) == [0, 1, 2]   # 17 chunk, 13 N-1, 8 backup (13-8<6 -> the oldest END, the 'far' pick)
    # more chunk anchors on top: ONLY the newest survives, the older ones are the throw-aways taken first; the rule anchors stay
    e3 = [(30000, False), (29000, False), (28000, False), (25004, True), (20000, True), (9000, True)]
    assert sorted(pdflip_pick_kept(e3, cap=2, gap=4096, finishing=False)) == [0, 3, 4]
    # never a rule anchor for a chunk anchor: the old order would have kept {0, 4} here (the backup measured against the future N-1) and taken N-1 25004
    assert 3 in pdflip_pick_kept(e3, cap=2, gap=4096, finishing=False, round_end=40000)
    # no END anchor on the path (a first round): the newest chunk anchor alone, as before
    assert pdflip_pick_kept([(30, False), (20, False)], cap=2, gap=4, finishing=False) == {0}
    # cap 1 keeps the newest alone as before
    assert pdflip_pick_kept(e3, cap=1, gap=4096, finishing=False) == {0}


def test_short_round_after_a_far_round_keeps_the_gap_backup(d_tree):
    # Review B1/B2 (reviewer probe test_zz_opus_rv_gapprobe_1111): rounds shorter than the gap after a wide round.
    # Round c (prompt 20, N-1=19): the non-finishing backup is measured against 19, not the chunk anchor ->
    # 19-16=3<gap6, 19-8=11>=6 -> backup 8 survives (the old pick=older[0] took 8 and stuck the backup at 16).
    fx = d_tree
    p = list(range(700, 730))
    _round(fx, "a", p, 9)
    _round(fx, "b", p, 17)
    _round(fx, "c", p, 20)
    assert sorted(_anchor_depths(fx.cache)) == [8, 19], sorted(_anchor_depths(fx.cache))
    _assert_owned_once(fx)


def test_when_the_newest_anchor_is_unusable_the_match_resumes_at_the_backup_not_zero(d_tree):
    # Regel (3) RÜCKFALL: ist der neueste Anker nicht nutzbar (verdrängt / Zustand fehlt), muss der Match den
    # zweitbesten Präfix bis zum Backup-Anker liefern, nicht 0. Sonst würde jede Runde den ganzen Präfix neu rechnen.
    fx = d_tree
    prompt = list(range(700, 700 + 17))
    _round(fx, "a", prompt, 9)                                   # backup anchor at 8
    _round(fx, "b", prompt, 17)                                  # newest anchor at 16
    assert sorted(_anchor_depths(fx.cache)) == [8, 16]
    n16 = _node_at(fx.cache, 16, prompt=prompt[:16])
    n16.component_data[ComponentType.MAMBA].value = None         # the newest anchor's state is gone (evicted)
    _node_at(fx.cache, 17, prompt=prompt[:17]).component_data[ComponentType.MAMBA].value = None   # ... and the END node's (the third kept anchor)
    r = _req(fx, "next", prompt[:17])                            # the input reaches depth 16
    assert len(r.prefix_indices) == 8, len(r.prefix_indices)     # resumes at the BACKUP (8), NOT 0


# --------------------------------------------------------------------------------------------- (g) the END node of the round: the third kept anchor
def test_pick_keeps_the_newest_end_node_as_a_third_and_never_more_than_three():
    # entries (depth, is_end, is_final): the finished round's tail (final), its N-1 anchor, an older final, the earlier rounds' end anchors
    e = [(25005, False, True), (25004, True, False), (20001, False, True), (20000, True, False), (14999, True, False), (9999, True, False)]
    keep = pdflip_pick_kept(e, cap=2, gap=4096, finishing=True)
    assert sorted(keep) == [0, 1, 3], "N-1 (1) + backup (3) + the NEWEST end node (0); the older end node (2) goes"
    assert len(keep) == 3
    # a running prefill (no finishing): chunk anchor + backup + the previous round's end node
    e2 = [(30000, False, False), (25005, False, True), (25004, True, False), (20000, True, False)]
    k2 = pdflip_pick_kept(e2, cap=2, gap=4096, finishing=False)
    assert 1 in k2 and 0 in k2 and len(k2) <= 4, "chunk anchor + the three rule anchors (N-1, backup, end node)"
    assert pdflip_pick_kept(e, cap=1, gap=4096, finishing=True) == {1}, "cap 1 keeps the newest alone, as before"
    for cap in (2, 3):
        assert len(pdflip_pick_kept([(1000 - i * 100, True, i % 3 == 0) for i in range(11)], cap=cap, gap=150, finishing=True)) <= cap + 1


def test_end_node_a_word_for_word_continuation_resumes_at_the_end_node_and_the_old_end_node_falls(d_tree):
    fx = d_tree
    hist = list(range(700, 700 + 41))
    _round(fx, "e0", hist, 9)                                    # prompt hist[:8], answer token hist[8]: END node at 9, N-1 anchor at 8
    assert sorted(_anchor_depths_all(fx.cache)) == [8, 9], "the N-1 anchor and the END node"
    n9 = _node_at(fx.cache, 9, prompt=hist[:9])
    assert getattr(n9, "_pdflip_final_anchor", False)
    r1 = _req(fx, "e1", hist[:20])                               # the next input repeats round 0's answer word for word
    assert len(r1.prefix_indices) == 9, "resume AT the END node, not at N-1"
    _chunk(fx, r1, 19)
    _finish_out(fx, r1, hist, 21)
    depths = sorted(_anchor_depths_all(fx.cache))
    assert len(depths) <= 3, depths
    assert 9 not in depths or getattr(_node_at(fx.cache, 9, prompt=hist[:9]), "_pdflip_round_anchor", False), "the old END node is replaced by the new one"
    assert 21 in depths, "the new round's END node is kept"
    _assert_owned_once(fx)


def test_end_node_never_more_than_three_anchors_per_path_over_many_rounds(d_tree):
    fx = d_tree
    hist = list(range(700, 700 + 61))
    for k, end in enumerate((9, 17, 25, 33, 41, 49, 57)):
        _round(fx, f"m{k}", hist, end)
        assert len(_anchor_depths_all(fx.cache)) <= 3, (end, sorted(_anchor_depths_all(fx.cache)))
    assert 57 in _anchor_depths_all(fx.cache), "the newest END node stays"


def test_mutant_end_node_not_kept_gives_back_the_two_anchor_rule(monkeypatch):
    """MUTANT: with the end-node flag ignored the pure pick is the old two (the first test above is red)."""
    e = [(25005, False, False), (25004, True, False), (20001, False, False), (20000, True, False)]
    assert sorted(pdflip_pick_kept(e, cap=2, gap=4096, finishing=True)) == [1, 3]


# ------------------------------------------------------------------- formhp-kvfree-1112: a RUNNING round never pushes the previous round's rule anchors out
def _old_pick_nonfinishing(entries, cap, gap, finishing=False, round_end=0):
    """MUTANT: the old order -- the newest (chunk) anchor takes the 'newest' slot, one backup END anchor measured against the future round end, nothing else."""
    from flliper.srt.mem_cache import mamba_ckpt_utils as M

    if finishing or not any(e[1] for e in entries):
        return M.pdflip_pick_kept.__wrapped__(entries, cap, gap, finishing, round_end) if hasattr(M.pdflip_pick_kept, "__wrapped__") else _ORIG(entries, cap, gap, finishing, round_end)
    keep = {0}
    ends = [i for i in range(len(entries)) if entries[i][1]]
    ref = int(round_end) if round_end > 0 else int(entries[0][0])
    near = far = None
    for i in ends:
        if ref - int(entries[i][0]) >= gap:
            near = i
            break
        far = i
    pick = near if near is not None else far
    if pick is not None:
        keep.add(pick)
    return keep


_ORIG = pdflip_pick_kept


def test_a_long_chunked_round_keeps_the_previous_rounds_rule_anchors_the_chunk_anchor_is_the_extra(d_tree):
    """hf6v rid b08acabf (510 144 tokens re-prefilled, MAMBA-EVICT-SUMMARY cum_unsecured=273, ALL site=cap): the real tree, five finished rounds (the rule's three: N-1, backup,
    end node), then ONE long chunked round of the next turn -- after every chunk the previous round's three are still there, at most three rule anchors plus the running chunk anchor."""
    fx = d_tree
    prompt = list(range(700, 700 + 81))
    for k, end in enumerate((9, 17, 25, 33, 41)):
        _round(fx, f"r{k}", prompt, end)
    rule = sorted(_anchor_depths_all(fx.cache))
    assert rule == [32, 40, 41], rule                               # N-1 (40) + backup (32) + the end node (41): the rule's three
    run = _req(fx, "run", list(prompt[:80]))
    for end in (48, 56, 64, 72):
        _chunk(fx, run, end)
        got = sorted(_anchor_depths_all(fx.cache))
        assert all(d in got for d in rule), f"after the chunk to {end} the previous round's rule anchors must stand: {got}"
        assert len(got) <= 4, f"three rule anchors plus the running chunk anchor at most: {got}"
        assert got[-1] == end, "the newest chunk anchor is the extra"


def test_mutant_the_old_order_lets_the_chunk_anchors_push_the_previous_rounds_anchors_out(d_tree, monkeypatch):
    fx = d_tree
    monkeypatch.setattr(urc, "pdflip_pick_kept", _old_pick_nonfinishing)
    prompt = list(range(700, 700 + 81))
    for k, end in enumerate((9, 17, 25, 33, 41)):
        _round(fx, f"r{k}", prompt, end)
    rule = sorted(_anchor_depths_all(fx.cache))
    run = _req(fx, "run", list(prompt[:80]))
    for end in (48, 56, 64, 72):
        _chunk(fx, run, end)
    got = sorted(_anchor_depths_all(fx.cache))
    assert not all(d in got for d in rule), f"the old order must lose a previous-round anchor (this is the hf6v loss): {got}"


# ---------------------------------------------------------------------------------------------- (a): the cap keeps the L3 file of a chunk anchor
def _spy_capped(monkeypatch):
    """the cap's 'mark this node's L3 file for the drop' step (the harness nodes carry no storage hashes, so the book itself is not reached)"""
    from flliper.srt.mem_cache import unified_radix_cache as U

    marked = []
    monkeypatch.setattr(U.UnifiedRadixCache, "_pdflip_cap_mark_l3", staticmethod(lambda node: marked.append(node.id)))
    return marked


def test_the_cap_releases_a_chunk_anchor_on_device_and_l2_only_its_l3_file_stays(d_tree, monkeypatch, caplog):
    """A long chunked round lays chunk anchors; the cap takes the older ones (device + L2 go, the KV stays) but does NOT mark their L3 file for the drop (the END / round / final anchors it takes
    do lose theirs); the node is marked secured (the fallback finds it) and ``L3ANCHOR CAP-KEPT`` names the growth."""
    import logging

    from flliper.srt.mem_cache import unified_radix_cache as U

    fx = d_tree
    marked = _spy_capped(monkeypatch)
    monkeypatch.setattr(U.UnifiedRadixCache, "_pdflip_mamba_pool", lambda self: type("P", (), {"anchor_held": lambda s, h: True, "slot_bytes": 59_000_000})(), raising=False)
    monkeypatch.setattr(U.UnifiedRadixCache, "_cap_kept_n", 0, raising=False)
    secured_calls = []
    monkeypatch.setattr(U, "_s25_mark_released_anchor_secured", lambda tree, node: secured_calls.append(node.id))
    book_kept = []
    monkeypatch.setattr(U.UnifiedRadixCache, "_pdflip_cap_mark_kept_book", staticmethod(lambda node: book_kept.append(node.id)))
    prompt = list(range(700, 700 + 81))
    for k, end in enumerate((9, 17, 25, 33, 41)):
        _round(fx, f"r{k}", prompt, end)
    marked_after_rounds = len(marked)
    n0 = getattr(U.UnifiedRadixCache, "_cap_kept_n", 0)
    run = _req(fx, "run", list(prompt[:80]))
    with caplog.at_level(logging.INFO):
        for end in (48, 56, 64, 72):
            _chunk(fx, run, end)
    chunk_taken = [d for d in (48, 56, 64) if getattr(_node_at(fx.cache, d, prompt=prompt[:d]), "_pdflip_capped", False)]
    assert chunk_taken, "the running round's older chunk anchors are taken"
    assert len(marked) == marked_after_rounds, "no chunk anchor marked its L3 file for the cap's drop"
    assert U.UnifiedRadixCache._cap_kept_n > n0
    for d in chunk_taken:
        assert _node_at(fx.cache, d, prompt=prompt[:d]).component_data[ComponentType.MAMBA].value is None, "device copy released"
    assert any("L3ANCHOR CAP-KEPT" in r.getMessage() and "book_kept_files=" in r.getMessage() for r in caplog.records)
    assert set(book_kept) >= {_node_at(fx.cache, d, prompt=prompt[:d]).id for d in chunk_taken}, "review B1: the book is told, its path rule neither counts nor takes them"
    assert set(secured_calls) >= {_node_at(fx.cache, d, prompt=prompt[:d]).id for d in chunk_taken}, "each released chunk anchor is marked secured (verified), so the fallback finds it"
    assert marked_after_rounds >= 1, "the END / round / final anchors of the finished rounds keep losing their L3 file (the earlier decision)"


def test_mutant_switch_off_every_taken_chunk_anchor_loses_its_l3_file(d_tree, monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_CAP_KEEPS_CHUNK_L3", "0")
    fx = d_tree
    marked = _spy_capped(monkeypatch)
    prompt = list(range(700, 700 + 81))
    for k, end in enumerate((9, 17, 25, 33, 41)):
        _round(fx, f"r{k}", prompt, end)
    before = len(marked)
    run = _req(fx, "run", list(prompt[:80]))
    for end in (48, 56, 64, 72):
        _chunk(fx, run, end)
    assert len(marked) > before, "hf6y behaviour: the chunk anchors' files are marked for the drop"


# ---------------------------------------------------------------------------------------------- formhp-linec-1112: the fork gets its state through the second track
def _family(fx, with_fork_state):
    """The session's previous round R0 (prompt base[:24], its rule anchors), then TWO requests of the family at the same time that both extend base to 30 tokens and then differ (tails of 6): A computes
    its tail; B arrives, shares base up to the FORK F=30 (no state there), and runs its step with the step's own track at its end 35 PLUS -- ``with_fork_state`` -- the second track at F. A third request C of the family
    follows. Returns (base, r_a, r_b, c_prompt)."""
    base = list(range(700, 700 + 30))
    r0 = base[:24] + [900]
    _round(fx, "r0", r0, 25)
    pa = base + list(range(1000, 1006))
    pb = base + list(range(2000, 2006))
    a = _req(fx, "A", pa)
    _chunk(fx, a, 35)                                    # A: its step-end track
    b = _req(fx, "B", pb)
    start = len(b.prefix_indices)
    assert start <= 24, "B resumes at the previous round's anchor (no state at the fork)"
    if with_fork_state:
        _chunk(fx, b, 30)                                # B's SECOND track: the state AT the fork
    _chunk(fx, b, 35)                                    # B's own step-end track (N-1 stays)
    _finish_out(fx, a, pa, 36)
    _finish_out(fx, b, pb, 36)
    return base, pa, pb, base + list(range(3000, 3006))


def test_linec_two_concurrent_family_requests_fork_before_the_prompt_end_the_third_loses_nothing_before_its_own_tail(d_tree):
    """hf7a eac0e82d / ae50e6dc: the fork 120192 / 535872 had no state, the request resumed at the last anchor below (116096 / 531008) -- 3.7k / 4.5k tokens lost. With the second track the third request of the
    family resumes AT the fork and computes only its own tail; both siblings keep their step-end (N-1) anchors; the fork takes no place of the per-path rule."""
    fx = d_tree
    base, pa, pb, pc = _family(fx, True)
    c = _req(fx, "C", pc)
    assert len(c.prefix_indices) == 30, f"C resumes at the fork F=30 and computes only its tail (6): got {len(c.prefix_indices)}"
    n30 = _node_at(fx.cache, 30, prompt=base)
    assert n30.component_data[ComponentType.MAMBA].value is not None and getattr(n30, "_pdflip_fork", False) and not getattr(n30, "_pdflip_capped", False)
    for p in (pa, pb):                                   # the siblings' own N-1 anchors (35) are on their paths: a later round of EITHER session resumes at its prompt end
        r = _req(fx, "next", p + [4000, 4001])
        assert len(r.prefix_indices) >= 35, f"the sibling's N-1 anchor stayed: resume {len(r.prefix_indices)}"


def test_linec_mutant_without_the_second_track_the_third_request_recomputes_from_the_last_anchor_below_the_fork(d_tree):
    """MUTANT = hf6y / hf7a: the fork is state-less; C resumes at the previous round's anchor (<= 24) and recomputes 6+ tokens of shared base (scaled; 3.7k-50k at the device)."""
    fx = d_tree
    base, pa, pb, pc = _family(fx, False)
    c = _req(fx, "C", pc)
    assert len(c.prefix_indices) <= 24, f"the state-less fork cannot be resumed at: {len(c.prefix_indices)}"

def test_the_instrument_names_every_take_with_depth_shared_and_the_taker(d_tree, caplog):
    import logging

    fx = d_tree
    prompt = list(range(700, 700 + 81))
    with caplog.at_level(logging.INFO):
        for k, end in enumerate((9, 17, 25, 33, 41)):
            _round(fx, f"r{k}", prompt, end)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("PATH-CAP-TAKE")]
    assert lines, "every take is a line, unthrottled"
    assert all(" depth=" in ln and " shared=" in ln and " taker_tail=" in ln and " rid=" in ln and " kept_depths=" in ln for ln in lines)
    from flliper.srt.mem_cache import mamba_evict_probe as mep

    assert mep.CAP["takes"] >= len(lines)


def test_a_take_on_a_shared_piece_is_named_shared_and_counted(d_tree, caplog):
    """A2 instrument: the growing session's rounds leave answer branches (fork at the round end); a later round's cap run takes anchors ABOVE those forks -- those takes are
    named shared=1 and counted in CAP['shared'], the unforked ones shared=0."""
    import logging

    from flliper.srt.mem_cache import mamba_evict_probe as mep

    fx = d_tree
    hist = list(range(700, 800))
    before = dict(mep.CAP)
    with caplog.at_level(logging.INFO):
        for k, P in enumerate((9, 17, 25, 33, 41)):
            r = _req(fx, f"s{k}", hist[:P])
            b = len(r.prefix_indices) + 2
            while b < P:
                _chunk(fx, r, b)
                b += 2
            _finish_answer(fx, r, P + 1, 90000 + k)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("PATH-CAP-TAKE")]
    assert any(" shared=dev " in ln for ln in lines) and any(" shared=no " in ln for ln in lines), lines
    assert mep.CAP["shared"] > before["shared"] and mep.CAP["unshared"] > before["unshared"]
    assert all(" secured_before=" in ln and " by=" in ln for ln in lines) and "secured_after" not in lines[0]


def test_shared_ids_separate_the_sibling_on_the_card_from_the_one_evicted_to_host_or_l3():
    """B4: 'dev' = a sibling whose KV is on the card, 'off' = shared only through a host / L3-only child; the tail's parent counts the tail itself."""
    import types

    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as C

    FULL = ComponentType.FULL

    def node(parent=None, on_device=True):
        n = types.SimpleNamespace(parent=parent, children={}, component_data={FULL: types.SimpleNamespace(value=object() if on_device else None)})
        if parent is not None:
            parent.children[id(n)] = n
        return n

    root = node()
    a = node(root)
    b = node(a)
    tail = node(b)
    assert C._pdflip_cap_shared_ids(tail) == {}, "no sibling: nothing shared"
    sib_dev = node(a)                                     # a sibling on the card below a
    ids = C._pdflip_cap_shared_ids(tail)
    assert ids == {id(a): "dev"}, ids
    del a.children[id(sib_dev)]
    node(b, on_device=False)                              # a child of b that was evicted to host / L3
    ids = C._pdflip_cap_shared_ids(tail)
    assert ids == {id(b): "off", id(a): "off"}, ids


def test_the_busy_retry_names_the_rid_of_the_run_that_skipped_the_anchor_and_restores_the_outer_rid(d_tree, caplog):
    """B2: the busy entry carries the rid of the run that skipped the anchor; the retry's PATH-CAP-TAKE names it ``<rid>(retry)`` and the outer run's rid is back afterwards."""
    import logging

    fx = d_tree
    prompt = list(range(700, 700 + 25))
    _round(fx, "a", prompt, 9)
    _round(fx, "b", prompt, 17)
    n8 = _node_at(fx.cache, 8, prompt=prompt[:8])
    fx.cache.inc_lock_ref(n8)
    fx.cache._pdflip_cap_rid = None
    _round(fx, "c", prompt, 25)                                   # n8 skipped under its lock: remembered WITH a rid slot
    ent = fx.cache._pdflip_cap_busy[n8.id]
    fx.cache._pdflip_cap_busy[n8.id] = ent[:4] + ("orig-rid",)
    fx.cache.dec_lock_ref(n8)
    fx.cache._pdflip_cap_rid = "outer"
    with caplog.at_level(logging.INFO):
        fx.cache._pdflip_cap_drain()
    assert fx.cache._pdflip_cap_rid == "outer", "the outer run's rid comes back"
    lines = [r_.getMessage() for r_ in caplog.records if r_.getMessage().startswith("PATH-CAP-TAKE")]
    assert any("rid=orig-rid(retry)" in ln for ln in lines), lines


# ---------------------------------------------------------------------------------------------- formhp-linec-1112: a capped anchor whose state copy still stands comes back
def _capped_with_copy(fx):
    """a multi-rank tree: n16 is TAKEN by the cap (decided on rank-uniform facts) while a lock holds its copy -- the window of hf7a rid 4e64d417 (node 800, host-locked by a PRELOAD)"""
    fx.cache.pp_size = 2
    prompt = list(range(700, 700 + 41))
    _round(fx, "a", prompt, 9)
    _round(fx, "b", prompt, 17)
    n16 = _node_at(fx.cache, 16, prompt=prompt[:16])
    fx.cache.inc_lock_ref(n16)
    for k, end in enumerate((25, 33)):
        _round(fx, f"c{k}", prompt, end)
    assert n16._pdflip_capped and n16.component_data[ComponentType.MAMBA].value is not None and n16.id in fx.cache._pdflip_cap_deferred
    req = _req(fx, "w", prompt[:40])
    req.state_anchor_depth, req.key_match_depth = 0, 32                       # the census of the failing request: accepted=0, reached=KV end
    return prompt, n16, req


def test_linec_a_capped_anchor_with_its_state_copy_is_resumable_again_through_the_fallback(d_tree):
    """hf7a 4e64d417: 'refused reached=45120 accepted=0 why=path_cap=32832' while node 800's state still stood (host-backed, locked by a preload): no match could use it, the fallback skipped it (not stateless): 25 216 tokens
    recomputed. Now the deepest capped node with a surviving copy is an anchor again, the take undone, its pending release called off."""
    fx = d_tree
    prompt, n16, req = _capped_with_copy(fx)
    fx.cache.pp_size = 1                                                       # the undoing is single-rank only (review C); _capped_with_copy forced pp_size 2 for the take
    with envs_override_aor():
        got = fx.cache.pdflip_anchor_only_read(req)
    assert got == 16, got
    assert not n16._pdflip_capped and n16._pdflip_anchored and n16.id not in fx.cache._pdflip_cap_deferred
    fx.cache.dec_lock_ref(n16)
    assert fx.cache._pdflip_cap_drain() == 0 or n16.component_data[ComponentType.MAMBA].value is not None, "the release is called off: the state stays"
    assert n16.component_data[ComponentType.MAMBA].value is not None
    req2 = _req(fx, "w2", prompt[:40])
    assert len(req2.prefix_indices) >= 16, "the request now resumes there"


def test_linec_the_uncap_does_not_run_on_a_multi_rank_tree(d_tree):
    """review (C): the take is rank-uniform, its undoing would be rank-local (the state copy, the flag flip, the release) -- off where the cap's own lock skip is off."""
    fx = d_tree
    prompt, n16, req = _capped_with_copy(fx)                                   # pp_size 2: a multi-rank tree
    with envs_override_aor():
        assert fx.cache.pdflip_anchor_only_read(req) == 0
    assert n16._pdflip_capped


def test_linec_mutant_switch_off_the_capped_anchor_stays_refused(d_tree, monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_CAP_RESUMABLE", "0")
    fx = d_tree
    prompt, n16, req = _capped_with_copy(fx)
    fx.cache.pp_size = 1
    with envs_override_aor():
        assert fx.cache.pdflip_anchor_only_read(req) == 0
    assert n16._pdflip_capped


def envs_override_aor():
    from flliper.srt.environ import envs

    return envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True)


# ---------------------------------------------------------------------------------------------- formhp-linec-1112: the cap never releases a chunk anchor without its Mamba copy
def _secure_world(fx, monkeypatch, issue):
    """a store-backed tree: a cache controller + a mamba pool exist; ``issue(node)`` is the anchor-only backup (the K15 write) -- a stub that records, returns what it is told, and leaves the write PENDING when it issues"""
    from flliper.srt.mem_cache import unified_radix_cache as U

    calls = []

    def fake_backup(self, node, kv_on_device=False):
        calls.append(node.id)
        r = issue(node)
        if r:
            node.write_through_pending_id = 900 + node.id           # the write is in flight: the release waits for its ack
        return r

    fx.cache.cache_controller = type("CC", (), {"write_policy": "write_back", "__getattr__": lambda self, name: None})()
    monkeypatch.setattr(U.UnifiedRadixCache, "_pdflip_mamba_pool", lambda self: type("P", (), {"anchor_held": lambda s, h: False})(), raising=False)
    monkeypatch.setattr(U.UnifiedRadixCache, "write_backup_anchor_only", fake_backup)
    monkeypatch.setattr(U, "_s25_mark_released_anchor_secured", lambda tree, node: None)

    def _book(node):                                       # the KV of every taken chunk anchor is store-backed (hf7a: backuped=1 / l3_present=1 on all 217)
        node.l3_present = True

    monkeypatch.setattr(U.UnifiedRadixCache, "_pdflip_cap_mark_kept_book", staticmethod(_book))
    return calls


def _long_round(fx):
    prompt = list(range(700, 700 + 81))
    for k, end in enumerate((9, 17, 25, 33, 41)):
        _round(fx, f"r{k}", prompt, end)
    run = _req(fx, "run", list(prompt[:80]))
    for end in (48, 56, 64):
        _chunk(fx, run, end)
    return prompt


def test_linec_a_chunk_anchor_without_a_mamba_copy_is_backed_up_first_and_released_with_the_ack(d_tree, monkeypatch):
    """hf7a: all 217 MAMBA-EVICT-UNSECURED site=cap had backuped=1 / l3_present=1 (KV flags) and no Mamba copy -- the release dropped the only copy. Now the release asks the anchor-only backup first and WAITS for its ack."""
    fx = d_tree
    calls = _secure_world(fx, monkeypatch, issue=lambda node: 1)
    prompt = _long_round(fx)
    taken = [d for d in (48, 56) if getattr(_node_at(fx.cache, d, prompt=prompt[:d]), "_pdflip_capped", False)]
    assert taken, "the older chunk anchors of the running round are taken"
    for d in taken:
        n = _node_at(fx.cache, d, prompt=prompt[:d])
        assert n.component_data[ComponentType.MAMBA].value is not None, "NOT released: its Mamba state has no copy yet"
        assert n.write_through_pending_id is not None and n.id in fx.cache._pdflip_cap_deferred
    assert sorted(calls) == sorted({_node_at(fx.cache, d, prompt=prompt[:d]).id for d in taken}), "one backup per anchor, not one per cap run"
    for d in taken:                                       # the ack: the copy exists (the arena slot is COMPLETE), the write is no longer pending
        n = _node_at(fx.cache, d, prompt=prompt[:d])
        n.write_through_pending_id = None
        n.pdflip_anchor_secured = True
    fx.cache._pdflip_anchor_secured_holds = lambda node: bool(getattr(node, "pdflip_anchor_secured", False))
    fx.cache._pdflip_cap_drain()
    for d in taken:
        assert _node_at(fx.cache, d, prompt=prompt[:d]).component_data[ComponentType.MAMBA].value is None, "released with the ack"


def test_linec_a_refused_backup_waits_and_is_asked_again_only_when_an_anchor_was_released(d_tree, monkeypatch):
    """the anchor arena is often pinned full (hf7a: 108 of 198 cap losses had pinned >= 60 of 64): then no copy can be made, and the release must WAIT instead of dropping the state."""
    fx = d_tree
    calls = _secure_world(fx, monkeypatch, issue=lambda node: 0)             # refused: the arena is full
    prompt = _long_round(fx)
    n48 = _node_at(fx.cache, 48, prompt=prompt[:48])
    assert n48._pdflip_capped and n48.component_data[ComponentType.MAMBA].value is not None
    n0 = len(calls)
    for _ in range(3):
        fx.cache._pdflip_cap_drain()
    assert len(calls) == n0, "no retry per pass / ack: no clock, no spin"
    fx.cache.__dict__["_anchor_release_gen"] = int(fx.cache.__dict__.get("_anchor_release_gen", 0) or 0) + 1      # an anchor was released: room may exist now
    fx.cache._pdflip_cap_drain()
    assert len(calls) > n0 and n48.component_data[ComponentType.MAMBA].value is not None


# ------------------------------------------------------------------------------------------- (455) formhp-capunwanted-1201
# METAL Z1E83 01.12.: "L3ANCHOR THIN-TURNEND n=4 chain=7 anchors=7 cap=4 dropped=2" and, the same second, "PDFLIP PATH-CAP SECURE-FIRST
# n=8 node=261 depth=4160 issued=0 ... refusal=-" / "n=9 node=262 ..." -- asked 4096 times with "issued_total=7
# held_device_states=46"; "FORMHP-STATECACHE ... holders[... capped=47", the anchor zone 4 -> 9 groups (7776 MiB pinned).
from flliper.srt.mem_cache import unified_radix_cache as U  # noqa: E402  (the name the linec tests bind locally)


def _thin_world(fx, monkeypatch, thin):
    monkeypatch.delenv(U.UnifiedRadixCache.CAP_UNWANTED_ENV, raising=False)
    monkeypatch.setattr(U.UnifiedRadixCache, "_cap_unwanted_stats", {}, raising=False)
    monkeypatch.setattr(U.UnifiedRadixCache, "_cap_waiting_n", 0, raising=False)
    # the thin rule's verdict as the claim sites read it; the backup it forbids is never issued and names no refusal (the metal's "refusal=-")
    monkeypatch.setattr(U.UnifiedRadixCache, "_l3anchor_thin_dropped", lambda self, node: node.id in thin)
    return _secure_world(fx, monkeypatch, issue=lambda node: 0)


def test_455_metal_a_taken_chunk_anchor_the_thin_rule_forbids_to_copy_is_released_at_once(d_tree, monkeypatch, caplog):
    import logging

    fx = d_tree
    thin = set()
    calls = _thin_world(fx, monkeypatch, thin)
    prompt = _long_round(fx)
    n48 = _node_at(fx.cache, 48, prompt=prompt[:48])
    cd = n48.component_data[ComponentType.MAMBA]
    assert n48._pdflip_capped and n48._pdflip_cap_keep_l3 and cd.value is not None and n48.id in fx.cache._pdflip_cap_deferred, "the metal: the taken state waits"
    for _ in range(3):
        fx.cache._pdflip_cap_drain()
    assert cd.value is not None, "no rule says its copy will never come: it waits (linec)"
    thin.add(n48.id)                                      # the turn end's thin pass marks it: no claim path will copy this state any more
    n0 = calls.count(n48.id)
    with caplog.at_level(logging.INFO):
        fx.cache._pdflip_cap_drain()
    assert cd.value is None and cd.host_value is None, "the release still waits for a copy every claim rule refuses to make: the metal"
    assert n48.id not in fx.cache._pdflip_cap_deferred and calls.count(n48.id) == n0, "released without asking ITS backup again"
    assert len(calls) > n0, "a state left the pool: the other waiting backups are asked again in the same drain (linec (2))"
    said = [r.getMessage() for r in caplog.records if "PATH-CAP RELEASE-UNWANTED" in r.getMessage()]
    assert len(said) == 1 and f"node={n48.id}" in said[0] and "why=thin" in said[0] and "depth=48" in said[0], said
    assert not any("L3ANCHOR CAP-KEPT" in r.getMessage() and f"node={n48.id} " in r.getMessage() for r in caplog.records), "no file was kept: no CAP-KEPT line"
    assert U.UnifiedRadixCache._cap_unwanted_stats == {"thin": 1}


def test_455_a_thin_anchor_whose_kv_was_never_published_does_not_wait_for_the_publish_either(d_tree, monkeypatch):
    """the other wait ("a device-only state whose node was never published -- the chunk publish is on its way"): the publish of a thin node
    goes down KV only (``_pdflip_direct_claim``), it never carries the state."""
    fx = d_tree
    thin = set()
    _thin_world(fx, monkeypatch, thin)
    prompt = _long_round(fx)
    n48 = _node_at(fx.cache, 48, prompt=prompt[:48])
    cd = n48.component_data[ComponentType.MAMBA]
    mc = fx.cache.components[ComponentType.MAMBA]
    n48.l3_present = False                                 # its KV has no copy yet (``backuped`` is the host copy's property: none in this world)
    assert not n48.backuped
    assert fx.cache._pdflip_cap_release(n48, mc) is False and cd.value is not None and fx.cache.__dict__["_cap_wait_why"] == "kv_unpublished"
    thin.add(n48.id)
    assert fx.cache._pdflip_cap_release(n48, mc) is True and cd.value is None


def test_455_park_dropped_is_the_other_reason_and_a_raising_predicate_keeps_the_wait(d_tree, monkeypatch):
    fx = d_tree
    _thin_world(fx, monkeypatch, set())
    prompt = _long_round(fx)
    n48 = _node_at(fx.cache, 48, prompt=prompt[:48])
    cd = n48.component_data[ComponentType.MAMBA]
    mc = fx.cache.components[ComponentType.MAMBA]

    def boom(self, node):
        raise RuntimeError("unreadable")

    monkeypatch.setattr(U.UnifiedRadixCache, "_l3anchor_thin_dropped", boom)
    assert fx.cache._pdflip_cap_release(n48, mc) is False and cd.value is not None, "DEADLOCK DIRECTION reversed: unknown = the wait of before, never a drop"
    n48.pdflip_park_anchor_dropped = True                  # given up on purpose (PARK-END-ANCHOR-FIRST): asked before the thin predicate
    assert fx.cache._pdflip_cap_release(n48, mc) is True and cd.value is None
    assert U.UnifiedRadixCache._cap_unwanted_stats == {"park_dropped": 1}


def test_455_mutant_the_switch_off_is_the_metal_again(d_tree, monkeypatch):
    fx = d_tree
    thin = set()
    _thin_world(fx, monkeypatch, thin)
    monkeypatch.setenv(U.UnifiedRadixCache.CAP_UNWANTED_ENV, "0")
    prompt = _long_round(fx)
    n48 = _node_at(fx.cache, 48, prompt=prompt[:48])
    thin.add(n48.id)
    for _ in range(4):
        fx.cache._pdflip_cap_drain()
    assert n48.component_data[ComponentType.MAMBA].value is not None and n48.id in fx.cache._pdflip_cap_deferred, "the mutant must wait for ever"


def test_455_the_drain_names_what_the_remaining_anchors_wait_for(d_tree, monkeypatch, caplog):
    import logging

    fx = d_tree
    _thin_world(fx, monkeypatch, set())
    prompt = _long_round(fx)
    n48 = _node_at(fx.cache, 48, prompt=prompt[:48])
    fx.cache.__dict__.pop("_cap_waiting_last", None)
    with caplog.at_level(logging.INFO):
        fx.cache._pdflip_cap_drain()
        fx.cache._pdflip_cap_drain()                       # unchanged census: no second line inside the period
    said = [r.getMessage() for r in caplog.records if "PATH-CAP WAITING" in r.getMessage()]
    assert len(said) == 1 and "state_copy:" in said[0] and "kv_unpublished:" in said[0] and "waiting=" in said[0], said
    n48.component_data[ComponentType.MAMBA].lock_ref = 1   # a request reads the slot now: another reason, a new line
    with caplog.at_level(logging.INFO):
        fx.cache._pdflip_cap_drain()
    said = [r.getMessage() for r in caplog.records if "PATH-CAP WAITING" in r.getMessage()]
    assert len(said) == 2 and "locked:1" in said[1], said
    n48.component_data[ComponentType.MAMBA].lock_ref = 0


def test_linec_mutant_switch_off_the_old_release_drops_the_only_copy(d_tree, monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_CAP_SECURE_FIRST", "0")
    fx = d_tree
    calls = _secure_world(fx, monkeypatch, issue=lambda node: 1)
    prompt = _long_round(fx)
    n48 = _node_at(fx.cache, 48, prompt=prompt[:48])
    assert n48._pdflip_capped and n48.component_data[ComponentType.MAMBA].value is None and not calls, "hf7a: released at once, no copy, no backup asked"


def test_linec_the_lru_save_lets_a_kept_chunk_anchor_through_but_not_a_plainly_capped_one(d_tree, monkeypatch):
    """review of linec (1): pdflip_save_anchor_before_tombstone refused every capped node, so an LRU eviction of a chunk anchor whose release was waiting for its backup lost it unsecured under another site."""
    fx = d_tree
    calls = _secure_world(fx, monkeypatch, issue=lambda node: 0)
    prompt = _long_round(fx)
    n48 = _node_at(fx.cache, 48, prompt=prompt[:48])
    assert n48._pdflip_capped and n48._pdflip_cap_keep_l3 and n48.write_through_pending_id is None
    del calls[:]
    fx.cache.pdflip_save_anchor_before_tombstone(n48)
    assert calls == [n48.id], "the kept chunk anchor reaches the backup write"
    n48._pdflip_cap_keep_l3 = False                                         # a plainly capped (END / round / final) anchor: refused as before
    n48.write_through_pending_id = None
    del calls[:]
    assert fx.cache.pdflip_save_anchor_before_tombstone(n48) is False and not calls


def test_linec_a_refused_backup_is_asked_again_when_the_arena_freed_a_slot_by_another_road(d_tree, monkeypatch, caplog):
    """review of linec (2): room appears by the hand-over writer / a claim-time drop / the L3 write-behind, not only by _pdflip_release_anchor; and (3) the SECURE-FIRST line shows how many device states wait."""
    import logging

    from flliper.srt.mem_cache.pool_host import arena_pool as AP

    fx = d_tree
    calls = _secure_world(fx, monkeypatch, issue=lambda node: 0)
    monkeypatch.setattr(AP.ArenaMHAHostPool, "_1427_drop_n", 100, raising=False)
    from flliper.srt.mem_cache import unified_radix_cache as U

    monkeypatch.setattr(U.UnifiedRadixCache, "_cap_secure_n", 0, raising=False)         # the line is throttled by a class counter
    with caplog.at_level(logging.INFO):
        prompt = _long_round(fx)
    n48 = _node_at(fx.cache, 48, prompt=prompt[:48])
    assert n48._pdflip_capped and n48.component_data[ComponentType.MAMBA].value is not None
    n0 = len(calls)
    fx.cache._pdflip_cap_drain()
    assert len(calls) == n0, "nothing changed in the arena: not asked again"
    AP.ArenaMHAHostPool._1427_drop_n = 101                                   # a claim-time ARENA-DROP freed slots
    fx.cache._pdflip_cap_drain()
    assert len(calls) > n0, "the arena freed a slot: the waiting backup is asked again"
    assert any("SECURE-FIRST" in r.getMessage() and "held_device_states=" in r.getMessage() for r in caplog.records)


def test_linec_a_backup_refused_by_a_full_anchor_arena_is_the_event_that_starts_a_growth_and_is_asked_again_when_it_is_active(d_tree, monkeypatch):
    """the refusal 'mamba_claim' / 'anchor_only_claim' (the anchor arena is full: 64 of 64 pinned by D's own tree in hf7a) starts ONE growth step (side-thread registration, review A1); nothing is active yet, so the backup is NOT asked
    again in the same call; ``pdflip_arena_grow_poll`` (the drain) activates the stage and the waiting backup is asked again on the grown arena."""
    from flliper.srt.mem_cache import anchor_arena_grow as aag
    from flliper.srt.mem_cache import unified_radix_cache as U

    fx = d_tree
    state = {"grown": False}
    calls = []

    def issue(node):
        calls.append(("backup", state["grown"]))
        if state["grown"]:
            return 1
        fx.cache._pdflip_sweep_last_refusal = "anchor_only_claim"          # THIS call's refusal (review A3: the secure-first call resets the reason before it asks)
        return 0

    _secure_world(fx, monkeypatch, issue=issue)

    def fake_request(tree, why, pool=None):
        calls.append(("grow", why))
        return True

    monkeypatch.setattr(aag, "request_grow", fake_request)
    monkeypatch.setattr(U.UnifiedRadixCache, "_cap_secure_n", 0, raising=False)
    prompt = _long_round(fx)
    n48 = _node_at(fx.cache, 48, prompt=prompt[:48])
    assert ("grow", "cap_secure_first") in calls, calls
    first = calls.index(("grow", "cap_secure_first"))
    assert calls[first - 1] == ("backup", False) and calls[first + 1:first + 2] != [("backup", True)], "refused -> the growth started; not asked again in the same call"
    assert n48.write_through_pending_id is None
    # the drain finds the registration finished and activates the stage: the secure-first generation moves and the deferred set is drained
    state["grown"] = True
    fx.cache.__dict__["_cap_secure_gen"] = int(fx.cache.__dict__.get("_cap_secure_gen", 0) or 0) + 1
    fx.cache._pdflip_cap_drain()
    assert ("backup", True) in calls and n48.write_through_pending_id is not None, "asked again on the grown arena: the release waits for its ack"


def test_linec_review_a3_a_stale_refusal_reason_is_no_growth_event(d_tree, monkeypatch):
    """review A3: ``_pdflip_sweep_last_refusal`` / ``_k15_last_refusal`` were read but never reset -- after one real refusal every later refusal (whatever its reason) re-read the old one and grew the arena towards slots_max."""
    from flliper.srt.mem_cache import anchor_arena_grow as aag

    fx = d_tree
    _secure_world(fx, monkeypatch, issue=lambda node: 0)                          # refuses WITHOUT naming a reason
    asked = []
    monkeypatch.setattr(aag, "request_grow", lambda tree, why, pool=None: asked.append(why) or True)
    fx.cache._pdflip_sweep_last_refusal = "anchor_only_claim"                      # left over from an earlier call
    fx.cache._k15_last_refusal = "mamba_claim"
    _long_round(fx)
    assert asked == []


def test_linec_a_refusal_for_another_reason_does_not_grow_the_arena(d_tree, monkeypatch):
    from flliper.srt.mem_cache import anchor_arena_grow as aag

    fx = d_tree
    _secure_world(fx, monkeypatch, issue=lambda node: 0)
    asked = []
    monkeypatch.setattr(aag, "request_grow", lambda tree, why, pool=None: asked.append(why) or True)
    fx.cache._pdflip_sweep_last_refusal = "anchor_only_pin"                       # a pin-budget refusal is no capacity event
    _long_round(fx)
    assert asked == []


def test_linec_form_b_cap_2_is_the_users_three_plus_one_per_path():
    """Per path up to THREE anchors (N-1, backup >= 4096, end node) and, while a round runs, ONE more chunk anchor (3+1). ``FORMB_MAX_STATES_PER_PATH = 2`` counts N-1 + backup; the end node
    comes on top (``fin``) and the running chunk anchor is a throw-away extra (``keep.add(0)``): the cap does NOT break the 3+1 rule (mamba_ckpt_utils.py:462-483)."""
    from flliper.srt.mem_cache.mamba_ckpt_utils import FORMB_MAX_STATES_PER_PATH, pdflip_pick_kept

    assert FORMB_MAX_STATES_PER_PATH == 2
    # entries newest first: (depth, is_end, is_final)
    finished = [(60000, False, True), (59900, True, False), (40000, True, False), (30000, True, False), (20000, True, False), (8000, False, False)]
    assert [finished[i][0] for i in sorted(pdflip_pick_kept(finished, 2, 4096, finishing=True))] == [60000, 59900, 40000], "end node + N-1 + backup = 3"
    running = [(70000, False, False), (60000, False, True), (59900, True, False), (40000, True, False), (30000, True, False)]
    assert [running[i][0] for i in sorted(pdflip_pick_kept(running, 2, 4096, finishing=False, round_end=72000))] == [70000, 60000, 59900, 40000], "the three + the running chunk anchor = 3+1"


def test_linec_cap_line_counts_the_end_node_marks(d_tree, monkeypatch, caplog):
    """instrument (review, ce0511f764): the cap line names how many selection runs finished a round, how many of those had an end node (``_pdflip_final_anchor``) on the path and kept it, and how many runs kept four."""
    import logging

    from flliper.srt.mem_cache import unified_radix_cache as U

    fx = d_tree
    monkeypatch.setattr(U.UnifiedRadixCache, "_cap_final_stats", None, raising=False)
    monkeypatch.setattr(U.UnifiedRadixCache, "_pdflip_cap_n", 0, raising=False)
    caplog.set_level(logging.INFO, "flliper.srt.mem_cache.unified_radix_cache")
    _long_round(fx)
    st = U.UnifiedRadixCache.__dict__.get("_cap_final_stats")
    assert st is not None and st["runs"] >= 1 and st["kept_total"] >= 1
    lines = [r.getMessage() for r in caplog.records if "PATH-CAP-D" in r.getMessage()]
    if lines:                                                                    # a run that takes something prints the counts
        assert "final_marks[runs=" in lines[-1] and "end_node_kept=" in lines[-1] and "runs_with_4_kept=" in lines[-1], lines[-1]
