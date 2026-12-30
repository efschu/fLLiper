# SPDX-License-Identifier: Apache-2.0
"""FORMHP-END-ANCHOR through the GDN prompt kernels: the state a prompt pass keeps is the state after exactly the tokens it is filed under.

Three parts have a say in which rows a kept state has read: the scheduler's track rule (``ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend``, with the rule for a prompt that ends on the grid), the
backend's metadata, built from the scheduler's lists without asking the card (FORMHP-PREPARE-NOSYNC) or read from it, and the prompt kernels, which cut the pass where the metadata names a place
(FORMHP-GDN-PROMPT, ``gdn_prompt.maybe``). Here all three are the real ones, on the layouts of the model's pool; the three launches are the step-by-step form of the same arithmetic. For prompts of n x 64 - 1,
n x 64 and n x 64 + 1 tokens, alone and together in one pass, new and carried on:
  * the prompt kernels take the pass -- a pass that keeps a state inside itself and does not name its place is handed back to the chain of kernels from before (right, and slower);
  * the state and the conv's window in the kept slot are the ones a computation of exactly the key's tokens ends with, and the tree has a key of that length;
  * the rest of the prompt, computed from the kept state, ends where the whole pass ends.
MUTANTS, each red: the lists' way that names no place (as it was before 2026-12-25), a place one grid point off, the last state of a prompt on the grid filed under its own length."""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_qwen_gdn_prompt_1223 as gdn  # noqa: E402
import test_formhp_qwen_turn_cut_1223 as turn  # noqa: E402
from flliper.jit_kernel import gdn_prompt_basalt as K  # noqa: E402
from flliper.srt.layers import gdn_prompt as gp  # noqa: E402
from flliper.srt.layers.attention import hybrid_linear_attn_backend as B  # noqa: E402
from flliper.srt.managers import schedule_batch as sb  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.mamba_component import state_has_key  # noqa: E402
from flliper.srt.model_executor.forward_context import ForwardContext, forward_context  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_qwen_gdn_prompt_1223 import steps  # noqa: E402,F401 -- the fixture: the three launches, one token after the other
from test_formhp_qwen_turn_cut_1223 import _env as turn_env  # noqa: E402,F401 -- the fixture: the server's track grid

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

GRID = 64
#: the tree as the server builds it: keys of token pairs, exact, whole pages
TREE = types.SimpleNamespace(is_eagle=True, bigram_anchor_exact=True, page_size=GRID)
WAYS = {"the scheduler's lists": "1", "read from the card": "0"}


@pytest.fixture(params=list(WAYS))
def way(request, monkeypatch, turn_env, steps):  # noqa: F811
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_PREPARE_NOSYNC", WAYS[request.param])
    _fresh(monkeypatch)
    return request.param


def _fresh(monkeypatch):
    monkeypatch.setattr(gp, "_on_card", lambda t: True)
    monkeypatch.setattr(gp.PromptState, "ok", True)
    monkeypatch.setattr(gp, "KEPT", {"here": 0, "back": 0})


def _tracked(reqs):
    """What the scheduler gives the pass: per request (is a state kept, the length the kernels are told, the length the tree files it under)."""
    host = types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(get_mamba_ping_pong_other_idx=lambda i: 1 - i), tree_cache=TREE, token_to_kv_pool_allocator=types.SimpleNamespace(page_size=GRID))
    out = []
    for i, (prefix, rows) in enumerate(reqs):
        ids = list(range(prefix + rows))
        r = types.SimpleNamespace(rid=str(i), origin_input_ids=ids, full_untruncated_fill_ids=ids, output_ids=[], prefix_indices=range(prefix), extend_range=types.SimpleNamespace(start=prefix, end=prefix + rows, length=rows),
                                  mamba_ping_pong_track_buffer=torch.tensor([20 + i, 35]), mamba_next_track_idx=0, mamba_branching_seqlen=None, mamba_last_track_seqlen=None, session_id=None, extra_key=None,
                                  cache_protected_len=prefix, input_embeds=None, multimodal_inputs=None)
        e = sb.ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend(host, r)
        assert not e.track_mask or int(e.track_index) == 20 + i
        out.append((bool(e.track_mask), int(e.track_seqlen), r.mamba_last_track_seqlen if e.track_mask else None, r))
    return out


def _pass(reqs, seed=7, keep=None):
    """One prompt pass: the scheduler's rule, the real metadata, the prompt kernels. -> (inputs, the pool before, the pool after, the metadata, the rows or None, the kept lengths)."""
    kept = _tracked(reqs) if keep is None else keep(_tracked(reqs))
    c = gdn._case(sum(n for _p, n in reqs), seed)
    c["w"], c["gamma"] = c["w"].to(torch.bfloat16).float(), c["gamma"].to(torch.bfloat16).float()
    pool, g = turn.Pool(reqs), torch.Generator().manual_seed(seed + 1)
    pool.conv = torch.randn(turn.SLOTS, K.QKV, 3, generator=g).to(torch.bfloat16)
    pool.ssm = torch.randn(turn.SLOTS, K.HV, K.S, K.S, generator=g) * 0.2
    for r, (prefix, _n) in enumerate(reqs):
        if prefix == 0:
            pool.ssm[5 + r] = 0.0
    be, fb = turn._backend(pool), turn._batch(reqs, [], [False] * len(reqs))
    if any(k[0] for k in kept):
        fb.mamba_track_mask_cpu, fb.mamba_track_seqlens_cpu = [k[0] for k in kept], [k[1] for k in kept]
        fb.mamba_track_mask, fb.mamba_track_seqlens = torch.tensor(fb.mamba_track_mask_cpu), torch.tensor(fb.mamba_track_seqlens_cpu)
        fb.mamba_track_indices = torch.arange(20, 20 + len(reqs))
    before = types.SimpleNamespace(conv=pool.conv.clone(), ssm=pool.ssm.clone())
    with forward_context(ForwardContext(attn_backend=be)):
        be.init_forward_metadata(fb)
        out = gp.maybe(gdn._mixer(c), c["qkvz"], c["ba"], fb)
    return c, before, pool, be.forward_metadata, out, kept


def _near(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm()) < 2e-3


def _as_filed(c, before, pool, reqs, kept):
    """Every kept state and window against the computation of exactly the tokens it is filed under."""
    n = 0
    for i, ((prefix, rows), (on, _told, key, req)) in enumerate(zip(reqs, kept)):
        if not on:
            continue
        assert prefix < key <= prefix + rows and state_has_key(TREE, req, key), (prefix, rows, key)
        win, st, _ = gdn._after(c, before, reqs, i, key - prefix)
        assert torch.equal(pool.conv[20 + i], win) and _near(pool.ssm[20 + i], st), (prefix, rows, key)
        n += 1
    return n


ALONE = [(p, n * GRID + d) for p in (0, 128) for n in (1, 2, 3) for d in (-1, 0, 1)]


@pytest.mark.parametrize("prefix,rows", ALONE)
def test_a_prompt_around_the_grid_keeps_the_state_of_its_key(way, prefix, rows):
    reqs = [(prefix, rows)]
    c, before, pool, md, out, kept = _pass(reqs)
    # below two grid steps a prompt that ends on the grid keeps none, and one shorter than a step has none
    assert kept[0][0] is (rows >= (2 * GRID if rows % GRID == 0 else GRID))
    assert out is not None and out.shape[0] == rows                                              # the prompt kernels computed the pass
    assert _as_filed(c, before, pool, reqs, kept) == int(kept[0][0])
    if kept[0][0]:
        key = kept[0][2]
        assert key == prefix + ((rows - 1) // GRID * GRID if rows % GRID == 0 else rows // GRID * GRID)
        assert [tuple(x) for x in md.track_h_cuts] == [(0, key - prefix)]                          # inside the pass, and named
        # the next question goes on from the kept state: the rest of the rows ends where the whole pass ended
        q, ba, at = c["qkvz"][key - prefix:], c["ba"][key - prefix:], pool.conv[20].float()
        _n, _y, st = K.reference(q, (ba[:, :K.HV], ba[:, K.HV:]), at, c["w"], c["a_log"], c["dt"], pool.ssm[20], c["gamma"], gdn.EPS, True)
        assert _near(pool.ssm[5], st)


def test_the_three_lengths_in_one_pass(way, caplog):
    reqs = [(0, 5 * GRID - 1), (128, 5 * GRID), (64, 5 * GRID + 1)]
    with caplog.at_level("INFO"):
        c, before, pool, md, out, kept = _pass(reqs)
    assert "FORMHP-GDN-PROMPT a pass of 960 rows, 3 request(s), that keeps 3 state(s) inside itself went through the three kernels (mixers of such passes so far: 1 here, 0 handed back)" in caplog.text
    assert out is not None and [k[2] - p for k, (p, _n) in zip(kept, reqs)] == [256, 256, 320]
    assert sorted(tuple(x) for x in md.track_h_cuts) == [(0, 256), (1, 256), (2, 320)] and _as_filed(c, before, pool, reqs, kept) == 3
    for i, (_p, n) in enumerate(reqs):
        assert _near(pool.ssm[5 + i], gdn._after(c, before, reqs, i, n)[1])
    others = [s for s in range(turn.SLOTS) if s not in (5, 6, 7, 20, 21, 22)]
    assert torch.equal(pool.ssm[others], before.ssm[others]) and torch.equal(pool.conv[others], before.conv[others])


# ---- what the test above would let through if it looked at less ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rows", [2 * GRID - 1, 2 * GRID, 2 * GRID + 1])
def test_a_pass_that_does_not_name_the_place_is_handed_back_and_the_log_says_so(monkeypatch, turn_env, steps, caplog, rows):  # noqa: F811
    """The lists' way as it was: the indices without the places. Nothing is touched, the chain of kernels from before computes the pass."""
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_PREPARE_NOSYNC", "1")
    _fresh(monkeypatch)
    real = B.MambaAttnBackendBase._init_track_ssm_indices

    def silent(self, *a):
        got = real(self, *a)
        self._track_h_cuts = None
        return got

    monkeypatch.setattr(B.MambaAttnBackendBase, "_init_track_ssm_indices", silent)
    with caplog.at_level("INFO"):
        _c, before, pool, md, out, kept = _pass([(128, rows)])
    assert kept[0][0] and md.track_h_cuts is None and out is None and torch.equal(pool.ssm, before.ssm)
    assert "HANDED BACK" in caplog.text and "names the place of 0 of them" in caplog.text and gp.KEPT == {"here": 0, "back": 1}


def test_a_place_one_grid_point_off_is_seen(monkeypatch, turn_env, steps):  # noqa: F811
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    _fresh(monkeypatch)
    real = B.MambaAttnBackendBase._init_track_ssm_indices

    def off(self, *a):
        got = real(self, *a)
        self._track_h_cuts = [(r, n - GRID) for r, n in self._track_h_cuts]
        return got

    monkeypatch.setattr(B.MambaAttnBackendBase, "_init_track_ssm_indices", off)
    reqs = [(128, 3 * GRID + 1)]
    c, before, pool, _md, out, kept = _pass(reqs)
    assert out is not None
    with pytest.raises(AssertionError):
        _as_filed(c, before, pool, reqs, kept)


def test_the_last_state_of_a_prompt_on_the_grid_has_no_key(way):
    """The rule before FORMHP-END-ANCHOR: the state of the whole prompt, which the tree files 64 tokens too early."""
    reqs = [(128, 3 * GRID)]

    def before_the_rule(kept):
        _on, _told, _key, req = kept[0]
        return [(True, 128 + 3 * GRID, 128 + 3 * GRID, req)]

    c, before, pool, md, out, kept = _pass(reqs, keep=before_the_rule)
    assert out is not None and not md.track_h_cuts and not state_has_key(TREE, kept[0][3], kept[0][2])
    _win, early, _ = gdn._after(c, before, reqs, 0, 2 * GRID)                                     # what the key it gets stands for
    assert not _near(pool.ssm[20], early) and torch.equal(pool.ssm[20], pool.ssm[5])
