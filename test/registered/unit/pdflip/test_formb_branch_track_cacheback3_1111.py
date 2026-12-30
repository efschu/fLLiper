"""formhp-cacheback3-1111: the BRANCH TRACK (turn_anchor.d_branch_rides, NF rc32) is armed BY DEFAULT on a Form B tree, without the turn token.

hf6i rid 7222154f: prefix 269120, match branching 271872, ONE extend to 277938 -- upstream's track setup let the branching point REPLACE the step's own track,
so the request kept the fork anchor and had NONE at its prompt end (ROUND-ANCHOR lag_tokens=6066, ``FINISH-TRACK last_track=278016``). The branch track hands
the branching point to a SECOND track and keeps the step's own track at the step end grid point: no split, no extra pass, no end mark. Form B has page = FLA chunk =
64 (``page % chunk == 0``, the proven condition of ``d_branch_rides``). Hermetic, CPU: the REAL ``_mamba_radix_cache_v2_req_prepare_for_extend`` and
``turn_anchor.note_step`` of the rc32 tests, and the real UnifiedRadixCache of test_pdflip_turn_anchor_0929 for the tree.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import pathlib
import sys
from array import array
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.mem_cache.base_prefix_cache import MatchPrefixParams  # noqa: E402

_HERE = pathlib.Path(__file__).resolve().parent


def _load(name, path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


TA0 = _load("_turn_anchor_0929_for_formb_branch", _HERE / "test_pdflip_turn_anchor_0929.py")
RC32 = _load("_rc32_for_formb_branch", _HERE / "test_nf_rc32_forkanchor_branch_1022.py")


@pytest.fixture
def form_b_env(monkeypatch):
    """Group D + FLLIPER_FORMHP, NO turn token (what Form B ships); the P-style end mark is NOT armed."""
    from flliper.srt.pdflip import turn_anchor as ta

    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.delenv(TA0.TOKEN_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMB_BRANCH_TRACK", raising=False)
    monkeypatch.delenv("FLLIPER_PDFLIP_D_FORK_ANCHOR", raising=False)
    monkeypatch.setenv("FLLIPER_PDFLIP_BIGRAM_ANCHOR_EXACT", "1")
    monkeypatch.setattr(ta, "_INFLIGHT", [])
    monkeypatch.setattr(ta, "d_split_only_rank", lambda: False)
    monkeypatch.setenv("FLLIPER_FORMB_BRANCH_SLOT", "0")      # these tests pin cacheback3 (O)'s split-only ride; the slot form (formhp-linec-1112) is pinned below
    return monkeypatch, ta


@pytest.fixture
def form_b(form_b_env):
    import flliper.srt.managers.schedule_batch as sb

    monkeypatch, ta = form_b_env
    monkeypatch.setattr(sb, "get_server_args", lambda: SimpleNamespace(
        mamba_cache_chunk_size=64, mamba_checkpoint_interval=None,
        enable_mamba_extra_buffer=lambda: True, enable_mamba_extra_buffer_lazy=lambda: False))
    return monkeypatch, sb, ta


def _step(sb, ta, n, prefix, branching, *, page=64, free=(21, 22, 23), rid="r"):
    """The track setup of one step (the real helper) and the note_step schedule_batch makes right after it WITHOUT a token (tok=None) when the Form B branch
    track is armed -- what prepare_for_extend does per request."""
    ids = [7] * n
    alloc = TA0._Alloc(list(free))
    batch = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(get_mamba_ping_pong_other_idx=lambda i: 1 - i, mamba_allocator=alloc),
        token_to_kv_pool_allocator=SimpleNamespace(page_size=page))
    req = SimpleNamespace(rid=rid, origin_input_ids=array("q", ids), output_ids=[], return_logprob=False, input_embeds=None, session_id=None,
                          multimodal_inputs=None, prefix_indices=range(prefix), mamba_ping_pong_track_buffer=torch.tensor([0, 1]), mamba_next_track_idx=0,
                          mamba_branching_seqlen=branching, mamba_last_track_seqlen=None, cache_protected_len=prefix)
    req.extend_range = SimpleNamespace(start=prefix, end=n, length=n - prefix)
    batch.reqs = [req]
    entry = sb.ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend(batch, req)
    tok = ta.armed(None)
    assert tok is None, "Form B sets no turn token"
    assert ta.branch_armed(sb.get_server_args()) is True
    desc = ta.note_step(batch=batch, desc=None, req=req, row=0, prefix=prefix, end=n, track_mask=bool(entry.track_mask),
                        main_track=req.mamba_last_track_seqlen, chunk=64, page=page, tok=None)
    return req, desc, entry, alloc


def _plans(req):
    from flliper.srt.pdflip import turn_anchor as ta

    out = {}
    for kind, attr in (("turn", ta.PENDING_ATTR), ("close", ta.CLOSE_PENDING_ATTR), ("gen", ta.GEN_PENDING_ATTR), ("image", ta.IMAGE_PENDING_ATTR),
                       ("branch", ta.BRANCH_PENDING_ATTR)):
        p = getattr(req, attr, None)
        if p is not None:
            out[kind] = (int(p[0]), p[1] is not None)
    return out


def test_the_arming_matrix(form_b):
    mp, sb, ta = form_b
    assert ta.branch_formb_on() is True and ta.d_mode() is True and ta.armed(None) is None
    assert ta.d_branch_rides(sb.get_server_args(), 64, 64, False) is True, "page % chunk == 0"
    assert ta.d_branch_rides(sb.get_server_args(), 64, 128, False) is False, "page not a multiple of the chunk: upstream's replacement"
    assert ta.d_branch_rides(sb.get_server_args(), 64, 64, True) is False, "a request with output keeps the replacement"
    mp.setenv("FLLIPER_FORMB_BRANCH_TRACK", "0")
    assert ta.branch_formb_on() is False and ta.d_mode() is False and ta.d_branch_rides(sb.get_server_args(), 64, 64, False) is False
    mp.delenv("FLLIPER_FORMB_BRANCH_TRACK")
    mp.setenv("FLLIPER_PDFLIP_D_FORK_ANCHOR", "0")
    assert ta.branch_formb_on() is False, "group D plans nothing: wins"
    mp.delenv("FLLIPER_PDFLIP_D_FORK_ANCHOR")
    mp.setenv("FLLIPER_FORMHP", "0")
    assert ta.branch_formb_on() is False and ta.d_mode() is False, "no Form B: untouched"
    mp.setenv("FLLIPER_FORMHP", "1")
    mp.setenv("FLLIPER_PDFLIP_GROUP", "P")
    assert ta.branch_formb_on() is False


def test_hf6i_7222154f_keeps_the_step_end_track_and_rides_the_fork_on_a_second_track(form_b):
    """RED before: the branching point replaced the step's own track (main track 271872) -- no anchor at the prompt end."""
    mp, sb, ta = form_b
    n, prefix, br = 277938, 269120, 271872
    req, desc, entry, alloc = _step(sb, ta, n, prefix, br)
    end_grid = prefix + (n - prefix) // 64 * 64            # 277888: the step-end grid point
    assert req.mamba_last_track_seqlen == end_grid, "the step keeps its own track at the step end (lag <= one page), not at the fork"
    assert n - end_grid < 64
    assert _plans(req) == {"branch": (br, False)}, "only the branch track, SPLIT-ONLY: no slot, no turn / close / image / gen plan without the token"
    assert desc is None, "no gather row: pdflip_turn_tracks stays empty, the PF wavefront is not refused"
    assert alloc.free_ids == [21, 22, 23], "no slot drawn: no statecache eviction, no foreign holder"


def test_the_extend_that_ends_exactly_on_the_grid_still_tracks_the_end_and_the_fork(form_b):
    """(N - prefix) % 64 == 0: the step's own track is N itself; the fork is strictly below it."""
    mp, sb, ta = form_b
    prefix, br = 269120, 271872
    n = prefix + 136 * 64
    req, desc, _e, _a = _step(sb, ta, n, prefix, br)
    assert req.mamba_last_track_seqlen == n
    assert _plans(req) == {"branch": (br, False)} and desc is None


def test_a_fork_at_the_step_end_track_needs_no_plan_and_a_free_slot_is_never_taken(form_b):
    mp, sb, ta = form_b
    prefix, n = 269120, 277938
    req, desc, _e, alloc = _step(sb, ta, n, prefix, 277888)         # the fork IS the step-end grid point
    assert "branch" not in _plans(req)
    req2, desc2, _e2, _a2 = _step(sb, ta, n, prefix, 271872, free=())
    assert _plans(req2) == {"branch": (271872, False)} and desc2 is None, "no free slot or not: split-only, never an eviction"
    assert req2.mamba_last_track_seqlen == prefix + (n - prefix) // 64 * 64


def test_bigram_keys_count_n_minus_1_units_and_the_main_track_still_sits_within_a_page_of_the_end(form_b):
    """Form B forces bigram (EAGLE) keys: the step's units are N-1. The lag of the main track to the step end stays below one page."""
    mp, sb, ta = form_b
    n_ids, prefix, br = 277938, 269120, 271872
    n = n_ids - 1
    req, desc, _e, alloc = _step(sb, ta, n, prefix, br)
    assert n - req.mamba_last_track_seqlen < 64 and req.mamba_last_track_seqlen == prefix + (n - prefix) // 64 * 64
    assert _plans(req) == {"branch": (br, False)} and desc is None


def test_a_branching_point_off_the_chunk_grid_keeps_upstreams_replacement(form_b):
    """(branching - prefix) % chunk != 0: the track setup does not take the branching point at all (upstream's own gate)."""
    mp, sb, ta = form_b
    req, desc, _e, _a = _step(sb, ta, 277938, 269120, 271873)
    assert "branch" not in _plans(req) and req.mamba_last_track_seqlen == 277888


def test_the_switch_off_is_upstreams_replacement(form_b):
    mp, sb, ta = form_b
    mp.setenv("FLLIPER_FORMB_BRANCH_TRACK", "0")
    ids = [7] * 277938
    alloc = TA0._Alloc([21, 22])
    batch = SimpleNamespace(req_to_token_pool=SimpleNamespace(get_mamba_ping_pong_other_idx=lambda i: 1 - i, mamba_allocator=alloc),
                            token_to_kv_pool_allocator=SimpleNamespace(page_size=64))
    req = SimpleNamespace(rid="r", origin_input_ids=array("q", ids), output_ids=[], return_logprob=False, input_embeds=None, session_id=None,
                          multimodal_inputs=None, prefix_indices=range(269120), mamba_ping_pong_track_buffer=torch.tensor([0, 1]), mamba_next_track_idx=0,
                          mamba_branching_seqlen=271872, mamba_last_track_seqlen=None, cache_protected_len=269120)
    req.extend_range = SimpleNamespace(start=269120, end=277938, length=8818)
    batch.reqs = [req]
    sb.ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend(batch, req)
    assert req.mamba_last_track_seqlen == 271872, "off: the branching point replaces the step's own track, as before"


# -- the tree: a resumed request with a real match ---------------------------------------------------------------------
@pytest.fixture
def tree_env(form_b_env):
    # unigram only: the rc32 tree harness seeds no state under bigram keys (the seeded anchors do not survive the exact-bigram insert there); the bigram geometry
    # of the track setup is pinned at the step level above (test_bigram_keys_count_n_minus_1_units...)
    return form_b_env + (False,)


def _reader(fx, ta, branch_at, main):
    """The reader's prefill as RC32 does it, but through note_step WITHOUT the token (Form B)."""
    req = TA0._req(fx, RC32.R)
    mr = fx.cache.match_prefix(MatchPrefixParams(key=TA0._key(fx, RC32.R)))
    TA0._write_kv(fx, req, RC32.NR)
    if branch_at is not None:
        setattr(req, ta.BRANCH_POS_ATTR, branch_at)
    batch = SimpleNamespace(reqs=[req], req_to_token_pool=fx.pool)
    desc = ta.note_step(batch=batch, desc=None, req=req, row=0, prefix=len(req.prefix_indices), end=RC32.NR, track_mask=True, main_track=main,
                        chunk=1, page=1, tok=None)
    assert desc is None, "Form B branch-only plans no gather row"
    TA0._state(fx, req.mamba_pool_idx, TA0.S_END)
    RC32._finish(fx, req, RC32.NR)
    return req, mr


def _states_per_path(fx):
    """(max over root-to-leaf paths of the number of state-bearing nodes on it, depths of every state-bearing node)."""
    from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

    best, depths = 0, []
    stack = [(fx.cache.root_node, 0, 0)]
    while stack:
        node, d, k = stack.pop()
        for c in node.children.values():
            dd = d + len(c.key)
            cd = c.component_data[ComponentType.MAMBA]
            has = cd.value is not None or cd.host_value is not None
            if has:
                depths.append(dd)
            kk = k + (1 if has else 0)
            if not c.children:
                best = max(best, kk)
            stack.append((c, dd, kk))
    return best, depths


def test_the_resumed_request_ends_with_the_end_state_and_at_most_three_states_on_its_path(tree_env):
    """A real match (reached B inside the sibling's answer, accepted the shared anchor), the REAL per-path cap of group D: the fork is a boundary without a state
    (split-only), the path keeps at most three states, and the request's own end state is there."""
    mp, ta, bigram = tree_env
    fx = TA0._fixture(bigram)
    RC32._seed(fx)
    _req, mr = _reader(fx, ta, RC32.B, RC32.NR - 1)           # main track at the step end, the fork rides split-only
    assert mr.mamba_branching_seqlen == (RC32.B if not bigram else 64) or bigram, mr
    most, depths = _states_per_path(fx)
    assert most <= 3, (most, sorted(depths))
    assert max(depths) >= (RC32.NR - 1 if not bigram else RC32.NR - 2), ("the request's own end state is in the tree", sorted(depths))
    depth, state = TA0._claim(fx, RC32.SIDE_B)
    assert depth < RC32.B, "no state is written at the fork any more (no fourth state): a reader leaving there resumes at the shared anchor below"


def test_mutant_with_the_token_set_the_branch_plan_draws_a_slot_and_a_gather_row(form_b):
    """MUTANT of the review: the N form (a slot for the branch) shows up as a gather row and a drawn slot -- which the Form B form must never have. With
    the turn token set (group P / D with the token) the old behaviour is untouched."""
    mp, sb, ta = form_b
    mp.setattr(ta, "token", lambda: 1)
    alloc = TA0._Alloc([21, 22, 23])
    batch = SimpleNamespace(reqs=[None], req_to_token_pool=SimpleNamespace(mamba_allocator=alloc))
    req = SimpleNamespace(rid="r", cache_protected_len=0)
    desc = ta._note_branch_step(batch, None, req, 0, 269120, 277938, 277888, 64, 64, 271872)
    assert desc is not None and _plans(req)["branch"] == (271872, True) and alloc.free_ids != [21, 22, 23]


# ---------------------------------------------------------------------------------------------- formhp-linec-1112: the fork gets its state through the SECOND track
def test_linec_the_branch_track_draws_a_slot_and_a_gather_row_and_the_step_keeps_its_end_track(form_b):
    """hf7a rids eac0e82d / ae50e6dc (3.7k / 4.5k tokens), hf6y fork 20992: every fork was inserted state=split_only why=no_plan. Now the second track writes the state at the fork -- and the step's own track stays
    at the step end (the request never loses its N-1 anchor)."""
    mp, sb, ta = form_b
    mp.delenv("FLLIPER_FORMB_BRANCH_SLOT")
    n, prefix, br = 277938, 269120, 271872
    req, desc, entry, alloc = _step(sb, ta, n, prefix, br)
    end_grid = prefix + (n - prefix) // 64 * 64
    assert req.mamba_last_track_seqlen == end_grid, "the step keeps its own track at the step end: N-1 stays"
    assert _plans(req) == {"branch": (br, True)}, "the fork has a SLOT"
    assert desc is not None and len(desc) == 1, "one gather row"
    assert len(alloc.free_ids) == 2, "one slot drawn"


def test_linec_without_a_free_slot_or_on_a_split_only_rank_it_stays_split_only_and_the_switch_off_is_the_old_ride(form_b):
    mp, sb, ta = form_b
    mp.delenv("FLLIPER_FORMB_BRANCH_SLOT")
    req, desc, _e, alloc = _step(sb, ta, 277938, 269120, 271872, free=())      # no free slot: no eviction, no reserve -> split-only
    assert _plans(req) == {"branch": (271872, False)} and desc is None
    mp.setattr(ta, "d_split_only_rank", lambda: True)                           # a rank holding no recurrent state plans split-only
    req, desc, _e, alloc = _step(sb, ta, 277938, 269120, 271872)
    assert _plans(req) == {"branch": (271872, False)} and alloc.free_ids == [21, 22, 23]
    mp.setattr(ta, "d_split_only_rank", lambda: False)
    mp.setenv("FLLIPER_FORMB_BRANCH_SLOT", "0")                                 # MUTANT = hf6y / hf7a
    req, desc, _e, alloc = _step(sb, ta, 277938, 269120, 271872)
    assert _plans(req) == {"branch": (271872, False)} and desc is None and alloc.free_ids == [21, 22, 23]
    assert ta.formb_branch_slot_on() is False


# ---------------------------------------------------------------------------------------------- formhp-linec-1112: the twin's earlier request lays the state at the shared end
def _twin_reqs(head=18527, e_len=19905, w_len=19862, prefix=3840):
    from types import SimpleNamespace as NS

    common = list(range(1000, 1000 + head))
    e = NS(rid="E", extra_key=None, full_untruncated_fill_ids=array("q", common + list(range(50000, 50000 + e_len - head))),
           extend_range=NS(start=prefix, end=e_len), mamba_branching_seqlen=None)
    w = NS(rid="W", extra_key=None, full_untruncated_fill_ids=array("q", common + list(range(60000, 60000 + w_len - head))),
           extend_range=None, mamba_branching_seqlen=None)
    return e, w


def _twin_args(mp, sb, page=64):
    from types import SimpleNamespace as NS

    import flliper.srt.runtime_context as rc

    base = sb.get_server_args()
    sa = NS(**{**vars(base), "page_size": page})
    mp.setattr(rc, "get_server_args", lambda: sa)
    return sa


def test_linec_the_twin_wait_plans_the_state_at_the_shared_end_in_the_earlier_requests_step(form_b, caplog):
    """hf7a: PDFLIP-D-TWIN-PASS rid=c67e4c4c twin=57729d8e prefix=3840 shared=14687 -- the twin waited one pass, matched the KV deeper and found NO state at the shared end (fork 18496): it resumed at
    3840 and recomputed 14.6k. Now the earlier request's step carries a branch track at the shared end (grid of ITS step) and the waiter matches the state there."""
    from flliper.srt.pdflip import d_twin_pass as tw

    mp, sb, ta = form_b
    mp.delenv("FLLIPER_FORMB_BRANCH_SLOT")
    _twin_args(mp, sb)
    e, w = _twin_reqs()
    with caplog.at_level(logging.INFO):
        assert tw.waits(w, 3840, [e]) is True
    assert e.mamba_branching_seqlen == 18496, "the shared end 18527 rounded DOWN to the FLA grid of the earlier step (prefix 3840 + k * 64)"
    assert any("PDFLIP-D-TWIN-BRANCH" in r.getMessage() and "state_at=18496" in r.getMessage() for r in caplog.records)
    req, desc, entry, alloc = _step(sb, ta, 19905, 3840, e.mamba_branching_seqlen)
    assert _plans(req) == {"branch": (18496, True)}, "the earlier request's step plans the second track with a slot"
    assert desc is not None and len(desc) == 1 and req.mamba_last_track_seqlen == 3840 + (19905 - 3840) // 64 * 64, "its own track stays at the step end"


def test_linec_the_twin_branch_leaves_a_branching_point_of_its_own_and_the_switch_off_alone(form_b):
    from flliper.srt.pdflip import d_twin_pass as tw

    mp, sb, ta = form_b
    _twin_args(mp, sb)
    e, w = _twin_reqs()
    e.mamba_branching_seqlen = 9984                                # the earlier request has a fork of its own: untouched
    assert tw.waits(w, 3840, [e]) is True and e.mamba_branching_seqlen == 9984
    e, w = _twin_reqs()
    mp.setenv("FLLIPER_PDFLIP_D_TWIN_BRANCH", "0")                 # MUTANT: the old twin wait (waits, no state at the shared end)
    assert tw.waits(w, 3840, [e]) is True and e.mamba_branching_seqlen is None
    mp.delenv("FLLIPER_PDFLIP_D_TWIN_BRANCH")
    e, w = _twin_reqs(head=19900, e_len=19905, w_len=19904)        # the shared end is at the step end: no position strictly inside the step
    tw.waits(w, 3840, [e])
    assert e.mamba_branching_seqlen is None or e.mamba_branching_seqlen < 19905


def test_linec_the_twin_branch_needs_the_branch_track_to_ride_and_a_worthwhile_shared_span(form_b):
    """review (B): where the branch track does not RIDE (page not a multiple of the chunk, an earlier request with output, group not D) schedule_batch lets a branching point REPLACE the step's own track and the
    earlier request would lose its end anchor -- no plan there; and a shared span below FLLIPER_PDFLIP_D_TWIN_BRANCH_MIN_TOKENS (default 2048: 10 of 12 hf7a twin waits shared 100-1103) is not worth a slot."""
    from flliper.srt.pdflip import d_twin_pass as tw

    mp, sb, ta = form_b
    _twin_args(mp, sb, page=96)                                    # 96 % 64 != 0: upstream's replacement, not the ride
    e, w = _twin_reqs()
    assert tw.waits(w, 3840, [e]) is True and e.mamba_branching_seqlen is None
    _twin_args(mp, sb, page=64)
    e, w = _twin_reqs()
    e.output_ids = [1]                                             # a request with output keeps upstream's replacement
    tw.waits(w, 3840, [e])
    assert e.mamba_branching_seqlen is None
    e, w = _twin_reqs(head=3840 + 500)                             # a span of ~500 tokens: below the minimum
    tw.waits(w, 3840, [e])
    assert e.mamba_branching_seqlen is None
    mp.setenv("FLLIPER_PDFLIP_D_TWIN_BRANCH_MIN_TOKENS", "64")
    e, w = _twin_reqs(head=3840 + 500)
    tw.waits(w, 3840, [e])
    assert e.mamba_branching_seqlen is not None
