# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224: the match's branching point rides a track of its own with pages smaller than the chunk, too, once the host is the only process with a prefix tree (``turn_anchor.small_page_rides``).

The requests at the Nano (page 1, chunk 64), 24.12.2026: a prompt of 3 159 tokens branches at 1 792; that place took the step's only track, its state at 3 136 and the one at the start of its last
message were never kept. The next one, 3 149 of its 3 165 tokens in the tree, computes 1 373 again. The same with 1 984: 1 254 for 38.

The step is the REAL setup (``ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend`` + ``turn_anchor.note_step``), the tree the real one of test_pdflip_turn_anchor_0929. Every docstring names its MUTANT."""
from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
from array import array
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

import flliper.srt.managers.schedule_batch as sb  # noqa: E402
from flliper.srt import formhp_detach  # noqa: E402
from flliper.srt import runtime_context as rc  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import MatchPrefixParams  # noqa: E402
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


TA0 = _load("_turn_anchor_0929_for_small_page", _HERE / "test_pdflip_turn_anchor_0929.py")
INST, END_INST, CHUNK = 3, 4, 64


@pytest.fixture
def nano(monkeypatch):
    """The Mistral's host alone, behind the peers' detach: no group, "[INST]", pages of one token."""
    for k in ("FLLIPER_PDFLIP_GROUP", TA0.TOKEN_ENV, "FLLIPER_FORMB_BRANCH_TRACK", "FLLIPER_PDFLIP_D_FORK_ANCHOR", "FLLIPER_FORMB_BRANCH_SLOT", ta.BRANCH_SMALL_PAGE_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_BIGRAM_ANCHOR_EXACT", "1")
    monkeypatch.setattr(ta, "_INFLIGHT", [])
    monkeypatch.setattr(ta, "d_split_only_rank", lambda: False)
    monkeypatch.setattr(formhp_detach, "_HOST_DETACHED", True)
    old = dict(ta._MODEL)
    ta.set_model_token(INST, "inst", "test")
    sa = SimpleNamespace(mamba_cache_chunk_size=CHUNK, mamba_checkpoint_interval=None, enable_mamba_extra_buffer=lambda: True, enable_mamba_extra_buffer_lazy=lambda: False, page_size=1, disable_overlap_schedule=False)
    monkeypatch.setattr(sb, "get_server_args", lambda: sa)
    real = rc.get_server_args
    monkeypatch.setattr(rc, "get_server_args", lambda: sa)
    yield SimpleNamespace(sa=sa, mp=monkeypatch, real=real)
    ta._MODEL.clear()
    ta._MODEL.update(old)


def step(m, ids, prefix, branching, free=(21, 22, 23), output=()):
    """One whole-rest step of a request: where its own track lies, the second tracks {kind: (place, has a slot)}, the descriptor."""
    r = SimpleNamespace(rid="r", origin_input_ids=array("q", ids), full_untruncated_fill_ids=array("q", ids), output_ids=list(output), return_logprob=False, input_embeds=None, session_id=None, multimodal_inputs=None,
                        prefix_indices=range(prefix), mamba_ping_pong_track_buffer=torch.tensor([0, 1]), mamba_next_track_idx=0, mamba_branching_seqlen=branching, mamba_last_track_seqlen=None, cache_protected_len=prefix,
                        extend_range=Range(prefix, len(ids)))
    alloc = TA0._Alloc(list(free))
    batch = SimpleNamespace(req_to_token_pool=SimpleNamespace(get_mamba_ping_pong_other_idx=lambda i: 1 - i, mamba_allocator=alloc), token_to_kv_pool_allocator=SimpleNamespace(page_size=1), reqs=[r])
    entry = sb.ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend(batch, r)
    desc = ta.note_step(batch=batch, desc=None, req=r, row=0, prefix=prefix, end=len(ids), track_mask=bool(entry.track_mask), main_track=r.mamba_last_track_seqlen, chunk=CHUNK, page=1, tok=ta.armed(m.sa))
    second = {k: (int(p[0]), p[1] is not None) for k, a in (("turn", ta.PENDING_ATTR), ("branch", ta.BRANCH_PENDING_ATTR)) for p in [getattr(r, a, None)] if p is not None}
    return int(r.mamba_last_track_seqlen), second, desc


def users_prompt(n, turn):
    return [5] * turn + [INST] + [7] * (n - turn - 2) + [END_INST]


# ------------------------------------------------------------------------------------------------------------------------------------------------------ the step
def test_the_users_request_keeps_its_end_its_last_message_and_the_branching_point(nano):
    """7baefa: [0, 3 159), branching at 1 792: three states instead of one. MUTANT: the ride only with ``page % chunk == 0`` (the state at 3 136 and the last message's are gone again)."""
    main, second, desc = step(nano, users_prompt(3159, 3100), 0, 1792)
    assert main == 3136 and second == {"turn": (3072, True), "branch": (1792, True)}
    assert sorted(desc.targets) == [1792, 3072] and len(set(desc.rows)) == 1          # one more cut of the same row's pass
    nano.mp.setenv(ta.BRANCH_SMALL_PAGE_ENV, "0")
    main, second, _ = step(nano, users_prompt(3159, 3100), 0, 1792)
    assert main == 1792 and second == {}                                              # as it was


def test_the_next_request_finds_what_the_one_before_left(nano):
    """The two pairs of the log: how much is computed again when the next request shares ``reached`` tokens. MUTANT: as above."""
    for n, turn, br, prefix, reached, want in ((3159, 3140, 1792, 0, 3149, 3136), (3238, 3215, 1984, 1792, 3222, 3200)):
        main, second, _ = step(nano, users_prompt(n, turn), prefix, br)
        there = max(t for t in {main, *(p for p, slot in second.values() if slot)} if t <= reached)
        assert there == want
        nano.mp.setenv(ta.BRANCH_SMALL_PAGE_ENV, "0")
        main, second, _ = step(nano, users_prompt(n, turn), prefix, br)
        assert max(t for t in {main, *(p for p, slot in second.values() if slot)} if t <= reached) == br
        nano.mp.delenv(ta.BRANCH_SMALL_PAGE_ENV)


@pytest.mark.parametrize("why, detached, page, chunk, output, rides", [
    ("the host alone", True, 1, 64, False, True), ("the boot's warm phases: every rank still has a tree", False, 1, 64, False, False), ("a retracted request", True, 1, 64, True, False),
    ("a page that does not divide the chunk", True, 48, 64, False, False), ("the Qwen's pages, detached or not", False, 64, 64, False, True), ("no page", True, None, 64, False, False)])
def test_who_rides(nano, why, detached, page, chunk, output, rides):
    """MUTANTS: the ride during the warm phases (the ranks' trees part), for a request with output, for a page off the grid."""
    nano.mp.setattr(formhp_detach, "_HOST_DETACHED", detached)
    assert ta.d_branch_rides(nano.sa, page, chunk, output) is rides, why


def test_a_branching_point_off_the_steps_grid_and_a_full_pool(nano):
    """A prefix that ends off the grid (behind an answer): the setup takes no branching point, as before. Without a free slot the end state stays all the same: it is the request's own.
    MUTANT: the branching point taking the step's own track when it gets no slot."""
    assert step(nano, users_prompt(3159, 3100), 57, 1792)[1].get("branch") is None
    main, second, desc = step(nano, users_prompt(3159, 3100), 0, 1792, free=())
    assert main == 3136 and desc is None and second["branch"] == (1792, False)


# ------------------------------------------------------------------------------------------------------------------------------------------------------ the tree
def _ask(fx, ids, branch_at, main, value):
    """A request through the real tree: match, one pass whose second tracks are planned by ``note_step``, their states written, finished. -> the match"""
    n = len(ids)
    req = TA0._req(fx, ids)
    mr = fx.cache.match_prefix(MatchPrefixParams(key=TA0._key(fx, ids)))
    prefix = len(req.prefix_indices)
    TA0._write_kv(fx, req, n)
    if branch_at is not None:
        setattr(req, ta.BRANCH_POS_ATTR, branch_at)
    batch = SimpleNamespace(reqs=[req], req_to_token_pool=fx.pool)
    desc = ta.note_step(batch=batch, desc=None, req=req, row=0, prefix=prefix, end=n, track_mask=True, main_track=main, chunk=1, page=1, tok=INST)
    if desc is not None:
        for slot, t in zip(desc.slots, desc.targets):
            TA0._state(fx, slot, value + t / 1000.0)
        desc.done.update(desc.need)
    TA0._state(fx, req.mamba_pool_idx, value + n / 1000.0)
    req.kv_committed_len = req.kv_allocated_len = n
    fx.cache.cache_finished_req(req, is_insert=True)
    return mr


def test_three_requests_through_the_real_tree(nano):
    """A | B leaves A inside its text | C is B up to the last message. C resumes at B's last message, on the state B wrote there, and a fourth one that leaves where B did resumes at that place.
    MUTANT: the branch plan not taken over into the tree (the fourth starts at A's shared part again)."""
    for where in (rc, sb):                                                            # (the tree's fixture sets the server's own)
        nano.mp.setattr(where, "get_server_args", nano.real)
    fx = TA0._fixture(False)
    head, x, y = [11] * 20, [21] * 30, [31] * 30
    a, b, c, d = head + x + [INST, 41, END_INST], head + y + [INST, 42, 42, END_INST], head + y + [INST, 43, 43, 43, END_INST], head + [51] * 25 + [INST, 44, END_INST]
    _ask(fx, a, None, len(a) - 1, 100.0)
    m = _ask(fx, b, 20, len(b) - 1, 200.0)
    assert len(m.device_indices) == 0                                                 # nothing kept inside A's text: B is the first to leave it here
    m = _ask(fx, c, None, len(c) - 1, 300.0)
    assert len(m.device_indices) == 50                                                # head + y: the start of B's last message
    depth, state = TA0._claim(fx, d)
    assert (depth, state) == (20, pytest.approx(200.02, abs=0.5))                     # and the branching point, B's state there
