# SPDX-License-Identifier: Apache-2.0
"""formhp-u-1025: Form B host-only vocabulary heads. CPU only, no collective, no GPU.

Pinned here:
  * the predicate ``formhp_heads.vocab_is_unsharded`` (off on a classic boot, on under --formhp by default, on under an
    installed Form A role plan, off again with FLLIPER_FORMHP_HOST_ONLY_HEADS=0 and no plan);
  * weight loading: the host-only head holds the WHOLE vocabulary, a worker builds none (HostOnlyModule, no parameter);
  * LOGITS PARITY on a small config: the even TP=3 vocab shards (simulated: three real ``ParallelLMHead`` shards, the
    logits all-gather = concatenation in rank order) give the same logits, the same embedding (masked lookup + sum) and
    the same greedy tokens / DFlash2 candidates as the host-only full-vocab head, with no vocab collective;
  * the DFlash solo worker's vocab-local branch issues no collective;
  * the planner: slots 134/137/131 are the host-only layout, the counterfactual even split is printed next to it;
  * the FORMHP-HEADS line and the launcher's env seam.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import contextlib
import types
from unittest import mock

import pytest
import torch

from formhp_plan_vectors import follows

from flliper.srt import formhp_heads as fh
from flliper.srt import formhp_plan as fp
from flliper.srt import rank_role
from flliper.srt.environ import envs
from flliper.srt.form_a_construction import HostOnlyModule, skip_on_worker
from flliper.srt.layers import vocab_parallel_embedding as vpe
from flliper.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

VOCAB, HIDDEN, TP = 500, 16, 3  # padded to 576 (lcm 192): shards of 192 / 192 / 116 org rows, padding is real


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
@contextlib.contextmanager
def tp_rank(rank: int, size: int = TP):
    par = types.SimpleNamespace(tp_rank=rank, tp_size=size, attn_tp_rank=rank, attn_tp_size=size)
    with mock.patch.object(vpe, "get_parallel", lambda: par):
        yield


@contextlib.contextmanager
def formhp_env(on: bool = True, host_only: bool = True, plan=None):
    with envs.FLLIPER_FORMHP.override(on), envs.FLLIPER_FORMHP_HOST_ONLY_HEADS.override(host_only), \
            mock.patch.object(rank_role, "_INSTALLED_PLAN", plan):
        yield


def _load(mod, full: torch.Tensor):
    mod.weight_loader(mod.weight, full)


def _build(cls, *, enable_tp: bool, rank: int = 0):
    with tp_rank(rank), mock.patch.object(vpe, "tp_plan_active", lambda tp_size: tp_size > 1):
        return cls(VOCAB, HIDDEN, org_num_embeddings=VOCAB, params_dtype=torch.float32, enable_tp=enable_tp)


def _int_weight(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-4, 5, (VOCAB, HIDDEN), generator=g).float()


def _shards(cls, full):
    mods = [_build(cls, enable_tp=True, rank=r) for r in range(TP)]
    for m in mods:
        _load(m, full)
    return mods


# --------------------------------------------------------------------------
# the predicate
# --------------------------------------------------------------------------
def test_predicate_classic_boot_is_sharded():
    with formhp_env(on=False, host_only=True, plan=None):
        assert fh.host_only_heads_enabled() is False
        assert fh.vocab_is_unsharded() is False


def test_predicate_formhp_default_is_host_only():
    assert envs.FLLIPER_FORMHP_HOST_ONLY_HEADS.get() is True  # default ON
    with formhp_env(on=True, host_only=True, plan=None):
        assert fh.host_only_heads_enabled() is True
        assert fh.vocab_is_unsharded() is True  # the peer-detached TP=1 host world installs no role plan


def test_predicate_off_switch_and_form_a_plan():
    with formhp_env(on=True, host_only=False, plan=None):
        assert fh.vocab_is_unsharded() is False
    # an installed Form A role plan keeps F13 whatever the new switch says
    with formhp_env(on=True, host_only=False, plan=object()):
        assert fh.vocab_is_unsharded() is True
    with formhp_env(on=False, host_only=True, plan=object()):
        assert fh.vocab_is_unsharded() is True


def test_every_build_site_reads_the_one_predicate():
    root = os.path.dirname(os.path.dirname(fh.__file__))  # .../flliper
    srt = os.path.join(root, "srt")
    q = open(os.path.join(srt, "models", "qwen4_exp.py")).read()
    v = open(os.path.join(srt, "models", "qwen3_vl.py")).read()
    lp = open(os.path.join(srt, "layers", "logits_processor.py")).read()
    assert "enable_tp=not vocab_is_unsharded()," in q
    assert "enable_tp=not vocab_is_unsharded()," in v
    assert "if vocab_is_unsharded():\n            skip_all_gather = True" in lp
    # the old F13 spelling is gone from the three sites
    assert "enable_tp=not form_a_dense_is_unsharded()" not in q + v


# --------------------------------------------------------------------------
# weight loading: full vocab on the host only
# --------------------------------------------------------------------------
def test_loading_full_vocab_on_host_none_on_workers():
    full = _int_weight()
    with formhp_env(on=True, plan=None):
        host = _build(ParallelLMHead, enable_tp=not fh.vocab_is_unsharded(), rank=0)
    assert host.tp_size == 1 and host.shard_indices.org_vocab_start_index == 0
    assert host.shard_indices.org_vocab_end_index == VOCAB
    _load(host, full)
    assert torch.equal(host.weight[:VOCAB], full)  # every row, no mask, no shard

    # a Form A / Form B worker (role plan installed, rank 1): the module is a placeholder with no parameter
    plan = rank_role.RankRolePlan(("host", "worker", "worker"))
    for rank, builds in ((0, True), (1, False), (2, False)):
        with mock.patch.object(rank_role, "_INSTALLED_PLAN", plan), mock.patch.object(rank_role, "_INSTALLED_RANK", rank):
            for kind in ("embed_tokens", "lm_head"):
                ph = skip_on_worker(kind, f"model.{kind}")
                if builds:
                    assert ph is None
                else:
                    assert isinstance(ph, HostOnlyModule)
                    assert list(ph.parameters()) == [] and list(ph.buffers()) == []
                    assert getattr(ph, "weight", None) is None  # AttributeError subclass: introspection sees "absent"

    # the even TP=3 split (what the plan does NOT build): each rank a third, together the same rows
    shards = _shards(ParallelLMHead, full)
    assert {m.tp_size for m in shards} == {3}
    assert sum(m.shard_indices.num_org_elements for m in shards) == VOCAB
    assert max(m.weight.shape[0] for m in shards) < VOCAB


# --------------------------------------------------------------------------
# logits / embedding parity: simulated TP=3 shards vs the host-only head
# --------------------------------------------------------------------------
def test_logits_parity_sharded_tp3_vs_host_only_exact():
    full = _int_weight(1)
    host = _build(ParallelLMHead, enable_tp=False)
    _load(host, full)
    shards = _shards(ParallelLMHead, full)
    hs = torch.randint(-3, 4, (7, HIDDEN)).float()
    host_logits = torch.matmul(hs, host.weight[:VOCAB].T)
    # LogitsProcessor's all-gather: shard logits concatenated in rank order, then cut to the org vocab
    parts = [torch.matmul(hs, m.weight[: m.shard_indices.num_org_elements].T) for m in shards]
    gathered = torch.cat(parts, dim=-1)
    assert gathered.shape == host_logits.shape == (7, VOCAB)
    assert torch.equal(gathered, host_logits)  # integer-valued operands: bit-exact
    assert torch.equal(gathered.argmax(-1), host_logits.argmax(-1))


def test_logits_parity_sharded_tp3_vs_host_only_random_close():
    g = torch.Generator().manual_seed(5)
    full = torch.randn(VOCAB, HIDDEN, generator=g)
    host = _build(ParallelLMHead, enable_tp=False)
    _load(host, full)
    shards = _shards(ParallelLMHead, full)
    hs = torch.randn(9, HIDDEN, generator=g)
    host_logits = torch.matmul(hs, host.weight[:VOCAB].T)
    gathered = torch.cat([torch.matmul(hs, m.weight[: m.shard_indices.num_org_elements].T) for m in shards], dim=-1)
    torch.testing.assert_close(gathered, host_logits, rtol=0, atol=1e-5)
    assert torch.equal(gathered.argmax(-1), host_logits.argmax(-1))


def test_embedding_parity_masked_lookup_sum_vs_host_only():
    full = _int_weight(2)
    host = _build(VocabParallelEmbedding, enable_tp=False)
    _load(host, full)
    shards = _shards(VocabParallelEmbedding, full)
    ids = torch.tensor([0, 1, 191, 192, 383, 384, 498, 499, 5, 5])
    assert host.tp_size == 1  # no mask, no all-reduce in forward(); the lookup itself is the method below
    want = host.quant_method.embedding(host, ids)
    acc = torch.zeros_like(want)
    for m in shards:  # the embedding all-reduce = a sum of the shards' masked lookups (zeros where a shard does not own the row)
        si = m.shard_indices
        masked, in_mask = vpe.get_masked_input_and_mask(
            ids, si.org_vocab_start_index, si.org_vocab_end_index, si.num_org_vocab_padding,
            si.added_vocab_start_index, si.added_vocab_end_index)
        out = m.quant_method.embedding(m, masked.long())
        out.masked_fill_(in_mask.unsqueeze(-1), 0)
        acc += out
    assert torch.equal(acc, want)
    assert torch.equal(want, full[ids])


class _FakeTpGroup:
    world_size = TP

    def all_gather(self, *a, **k):  # pragma: no cover - must never run
        raise AssertionError("a vocab collective was issued on the host-only path")


def _bare_worker(local: bool):
    from flliper.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    w = DFlashWorkerV2.__new__(DFlashWorkerV2)
    w._solo_vocab_local = local
    w._draft_greedy_local_cap = 0
    w._draft_greedy_local_max_buf = None
    w._draft_greedy_local_arg_buf = None
    return w


def test_greedy_draft_sampling_parity_and_no_collective():
    """The worker's own sampler: a tp_size-1 head under a TP=3 group takes the local branch; its tokens equal the
    vocab-parallel reduction over the three shards (``vocab_parallel_argmax`` packs / selects what the gather moves)."""
    from flliper.srt.speculative import dflash_worker_v2 as dw

    full = _int_weight(3)
    host = _build(ParallelLMHead, enable_tp=False)
    _load(host, full)
    shards = _shards(ParallelLMHead, full)
    hs = torch.randint(-3, 4, (11, HIDDEN)).float()

    w = _bare_worker(True)
    with mock.patch.object(dw, "get_tp_group", lambda: _FakeTpGroup()):
        got = w._greedy_sample_from_vocab_parallel_head(hidden_states=hs, lm_head=host)

    packs = []
    for m in shards:
        si = m.shard_indices
        local = torch.matmul(hs, m.weight[: si.num_org_elements].T)
        packs.append(dw.vocab_shard_pack(local, int(si.num_org_elements), int(si.org_vocab_start_index)))
    want = dw.vocab_shard_select(torch.stack(packs, dim=0))
    assert torch.equal(got, want.long())
    assert torch.equal(got, torch.matmul(hs, full.T).argmax(-1))


def test_dflash2_candidates_parity_and_no_collective():
    from flliper.srt.models import dflash as md

    K = 4
    g = torch.Generator().manual_seed(9)
    full = torch.randn(VOCAB, HIDDEN, generator=g)
    host = _build(ParallelLMHead, enable_tp=False)
    _load(host, full)
    shards = _shards(ParallelLMHead, full)
    hs = torch.randn(6, HIDDEN, generator=g)

    stub = types.SimpleNamespace(
        lm_head=host,
        candidate_selector=types.SimpleNamespace(top_k=K),
        _transform_unary_logits=lambda x: x,
    )

    def _poison(*a, **k):  # pragma: no cover - must never run
        raise AssertionError("the host-only candidate path gathered across the TP group")

    with mock.patch.object(md, "get_parallel", lambda: types.SimpleNamespace(tp_size=TP)), \
            mock.patch.object(md, "_flashinfer_top_k", None), \
            mock.patch.object(md, "tensor_model_parallel_all_gather", _poison):
        ids, vals = md.DFlash2DraftModel.compute_candidates(stub, hs)

    # the sharded reference: per-shard top-k, then the two all-gathers, then the global top-k
    loc_vals, loc_ids = [], []
    for m in shards:
        si = m.shard_indices
        v, i = torch.topk(torch.matmul(hs, m.weight[: si.num_org_elements].T), K, dim=-1)
        loc_vals.append(v.float())
        loc_ids.append(i.long() + int(si.org_vocab_start_index))
    gv, gi = torch.cat(loc_vals, -1), torch.cat(loc_ids, -1)
    top_v, sel = torch.topk(gv, K, dim=-1)
    want_ids = torch.gather(gi, -1, sel).long()
    assert torch.equal(ids.sort(-1).values, want_ids.sort(-1).values)
    torch.testing.assert_close(vals.sort(-1).values, top_v.sort(-1).values, rtol=0, atol=1e-5)


# --------------------------------------------------------------------------
# the DFlash solo worker: vocab-local branch
# --------------------------------------------------------------------------
def test_solo_local_broadcasts_are_collective_free():
    from flliper.srt.speculative import dflash_worker_v2 as dw

    w = _bare_worker(True)
    hs = torch.zeros(3, HIDDEN)
    with mock.patch.object(dw, "get_tp_group", lambda: (_ for _ in ()).throw(AssertionError("tp group touched"))):
        assert w._solo_broadcast_draft_hidden(3, hs) is hs
        w._solo_broadcast_selector_sample(2, types.SimpleNamespace(is_all_greedy=False))
        with pytest.raises(RuntimeError, match="host-only vocabulary"):
            w._solo_broadcast_draft_hidden(3, None)
    assert w._verify_local_vocab_processor() is None


def test_solo_setup_shadow_with_host_only_module_does_not_need_a_head():
    from flliper.srt.speculative import dflash_worker_v2 as dw
    from flliper.srt.speculative import eagle_worker_v2 as ew

    w = _bare_worker(False)
    w._spec_solo_is_host = False
    w.draft_model_runner = types.SimpleNamespace()
    shadow_model = types.SimpleNamespace(lm_head=HostOnlyModule("lm_head", "lm_head"))
    w._target_worker = types.SimpleNamespace(model_runner=types.SimpleNamespace(model=shadow_model, dtype=torch.bfloat16))
    seen = []
    with formhp_env(on=True, plan=rank_role.RankRolePlan(("host", "worker", "worker"))), \
            mock.patch.object(ew, "install_shadow_draft_runner_surface", lambda r: seen.append(r)):
        w._solo_setup_vocab_broadcast()
    assert w._solo_vocab_local is True and len(seen) == 1

    # classic sharded vocab: the same shadow with a head-less module is still refused as before (default path unchanged)
    w2 = _bare_worker(False)
    w2._spec_solo_is_host = False
    w2.draft_model_runner = types.SimpleNamespace()
    w2._target_worker = w._target_worker
    with formhp_env(on=False, plan=None), pytest.raises(NotImplementedError):
        w2._solo_setup_vocab_broadcast()
    assert w2._solo_vocab_local is False


def test_shadow_branch_is_local_before_the_sharded_branch():
    src = open(dw_file()).read()
    a = src.index("if self._solo_is_shadow and self._solo_vocab_local:")
    b = src.index("elif self._solo_is_shadow:", a)
    local_body = src[a:b]
    assert "self._solo_broadcast_draft_block(draft_tokens)" in local_body
    for banned in ("embed_module(", "_solo_broadcast_draft_hidden(", "shadow_join_candidate_gather(",
                   "_greedy_sample_from_vocab_parallel_head("):
        assert banned not in local_body


def dw_file():
    from flliper.srt.speculative import dflash_worker_v2 as dw

    return dw.__file__


# --------------------------------------------------------------------------
# the numbers: bytes per card, the planner line
# --------------------------------------------------------------------------
def test_heads_bytes_host_only_vs_even_split_qwen38():
    host = fh.heads_bytes(head_precision="fp8", tp=1)
    assert host.rows == 248320
    assert host.embed == 248320 * 2560 * 2  # BF16 table
    assert host.lm_head == 248320 * 2560 + 248320 * 4  # FP8 weight + fp32 per-row scale
    assert host.codebooks == 2 * 248320 * 256 * 2  # DFlash2 selector codebooks, BF16
    assert fh.heads_bytes(head_precision="bf16").lm_head == 248320 * 2560 * 2
    assert fh.heads_bytes().lm_head == 248320 * 2560 * 2  # formhp-densebf16-1030: the default head is the checkpoint's BF16
    assert fh.heads_bytes(drafter="mtp").codebooks == 0
    third = fh.sharded_rank_bytes(3, head_precision="fp8")
    assert third.rows == 82816 == fh.even_shard_rows(248320, 3)  # lcm(64, 3) padding
    assert third.total * 3 >= host.total  # padding only adds
    # what a peer would hold under the even split and does NOT hold in Form B (bytes, fp8 head)
    assert third.total == 82816 * 2560 * 2 + (82816 * 2560 + 82816 * 4) + 2 * 82816 * 256 * 2
    with pytest.raises(ValueError):
        fh.heads_bytes(head_precision="int4")


def test_plan_slots_are_the_host_only_layout_and_the_counterfactual_is_a_line():
    cards = fp.RIG_CARDS_FORM_B()
    posts = fp.FormHPPosts.section_2_3(mtp_gib=2.51)
    # section 2.3 reproduction: its dense set held the shared experts + HC mixers in FP8 = the shared_hc "follow" arm
    # (formhp-sharedhc-1030; the default bf16 keeps them BF16 and costs the host alone, pinned at the end)
    # formhp-densebf16-1030: section 2.3's C2 (FP8 dense + FP8 head) is a switch now, named here
    c2 = dict(dense_precision="fp8", head_precision="fp8")
    plan = fp.solve_form_hp(cards, posts, fp.QWEN38_FLASH_NEXT_GEOMETRY, shared_hc_precision="follow", **c2)
    assert plan.host_only_heads is True
    assert plan.slots == (134, 137, 131)  # unchanged: the spec's embed+head post was always the host's alone
    assert plan.heads_peer_gib == 0.0
    # the spec post agrees with the arithmetic of the real tensors to < 0.01 GiB
    hb = fh.heads_bytes(head_precision="fp8")
    assert abs(plan.heads_host_gib - hb.target_heads / fh.GIB) < 0.01
    alt = plan.heads_layout_comparison()
    assert alt["slots"] == (144, 133, 126) and alt["host_only_heads"] is False
    line = plan.heads_line()
    assert "HOST-ONLY full vocab" in line and "-10 slots (134 vs 144)" in line and "0 on the 2 peer(s)" in line
    assert line in plan.report()

    sharded = fp.solve_form_hp(cards, posts, fp.QWEN38_FLASH_NEXT_GEOMETRY, host_only_heads=False, shared_hc_precision="follow",
                               **c2)
    assert sharded.slots == (144, 133, 126)
    assert sharded.heads_peer_gib == pytest.approx(sharded.heads_host_gib)
    assert "EVEN 3-way vocab split" in sharded.heads_line()
    assert sharded.heads_layout_comparison()["slots"] == (134, 137, 131)  # the comparison is symmetric
    # same host-only layout in the BF16 head switch: heads post is the full 2.37 GiB, the host loses the FP8 saving
    bf = fp.solve_form_hp(cards, posts, fp.QWEN38_FLASH_NEXT_GEOMETRY, dense_precision="fp8", head_precision="bf16",
                          shared_hc_precision="follow")
    assert bf.heads_host_gib == pytest.approx(2.37)
    assert bf.slots[0] < plan.slots[0] and bf.slots[1:] == plan.slots[1:]
    # formhp-sharedhc-1030 default (shared experts + HC BF16): only the host pays
    shc = fp.solve_form_hp(cards, posts, fp.QWEN38_FLASH_NEXT_GEOMETRY, **c2)
    assert shc.slots[0] < plan.slots[0] and shc.slots[1:] == plan.slots[1:]
    # formhp-densebf16-1030 default (BF16 dense + BF16 head, the checkpoint's precision): the full 2.37 GiB heads post on the host
    # alone, fewer host slots than any FP8 arm, peers unchanged
    d = fp.solve_form_hp(cards, posts, fp.QWEN38_FLASH_NEXT_GEOMETRY)
    assert (d.dense_precision, d.head_precision) == ("bf16", "bf16") and d.heads_host_gib == pytest.approx(2.37)
    assert d.slots[0] < min(bf.slots[0], shc.slots[0]) and d.slots[1:] == plan.slots[1:]


def test_boot_plan_carries_the_switch_and_the_line(monkeypatch):
    from flliper.srt import formhp_construct as fc

    # the C2 (FP8) layout this test is about; with the quantiser unwired the plan prices BF16 (WP11e)
    monkeypatch.setattr(fc, "DENSE_QUANT_WIRED", True)

    # formhp-densebf16-1030: BF16 is the default now -- the C2 numbers below are the FP8 switch, named
    b = fc.BootInputs(budgets_mib=(32607, 20480, 20480), dense_precision="fp8", head_precision="fp8")
    on = fc.solve_boot_plan(b)
    # regr-1031: the 26.10. vectors (106/140/140, 116/135/135) follow the intended planner books -- c2e7fd792 BAR1 swap region, 6d7e1673d
    # peerpost-1028, 0d34c92a1 hcpeak-1028, ab18a4c58 sharedhc-1030 (shared experts + HC mixers BF16), pdconc/prec12 posts (1029/1030)
    # .. (93/138/136) and three posts since: formhp_plan_vectors
    assert tuple(on.plan.slots) == (91, 135, 133) and follows(on)
    assert any(ln.startswith("FORMHP-PLAN   heads: HOST-ONLY full vocab") for ln in fc.plan_lines(on))
    with envs.FLLIPER_FORMHP_HOST_ONLY_HEADS.override(False):
        off = fc.solve_boot_plan(b)
    # (103/133/131 on 31.10.) and the same posts since: 2.15 experts fewer on the 5090, which had 103.03, 2.47 fewer on each 3080
    # qwen-1226: a 3080's prefill graph pieces are counted (87 MiB) and no longer a fixed 60: one expert fewer on each
    assert tuple(off.plan.slots) == (100, 130, 128) and follows(off) and off.plan.host_only_heads is False
    explicit = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), host_only_heads=True,
                                                dense_precision="fp8", head_precision="fp8"))
    assert tuple(explicit.plan.slots) == tuple(on.plan.slots)


# --------------------------------------------------------------------------
# FORMHP-HEADS line and the launcher seam
# --------------------------------------------------------------------------
def _runner(model, **kw):
    return types.SimpleNamespace(model=model, tp_rank=kw.pop("tp_rank", 0), **kw)


def test_heads_line_host_and_worker():
    full = _int_weight()
    emb = _build(VocabParallelEmbedding, enable_tp=False)
    head = _build(ParallelLMHead, enable_tp=False)
    _load(emb, full)
    _load(head, full)
    host_model = types.SimpleNamespace(model=types.SimpleNamespace(embed_tokens=emb), lm_head=head)
    worker_model = types.SimpleNamespace(
        model=types.SimpleNamespace(embed_tokens=HostOnlyModule("embed_tokens")), lm_head=HostOnlyModule("lm_head"))
    with formhp_env(on=True, plan=None):
        h = fh.heads_line(_runner(host_model))
        w = fh.heads_line(_runner(worker_model, tp_rank=1, is_form_a_worker=True))
        assert fh.log_heads_line(_runner(host_model)) == h
    nbytes = 2 * emb.weight.numel() * 4
    assert h.startswith("FORMHP-HEADS host_only=1 unsharded=1 role=host") and f"total_bytes={nbytes}" in h
    assert "embed_tokens[tp=1 rows=%d" % emb.weight.shape[0] in h
    assert "role=worker" in w and "embed_tokens[absent bytes=0] lm_head[absent bytes=0] total_bytes=0" in w
    with formhp_env(on=False, plan=None):
        assert fh.log_heads_line(_runner(host_model)) is None


def test_launcher_publishes_the_seam_and_an_explicit_env_wins():
    from flliper.srt.pdflip import formhp_launch as F

    assert F.FORMHP_ENV_DEFAULTS["FLLIPER_FORMHP_HOST_ONLY_HEADS"] == "1"
    assert F.FORMHP_ENV_DEFAULTS["FLLIPER_HICACHE_DRAIN_AGREE_EVERY"] == "8"
    assert envs.FLLIPER_FORMHP_HOST_ONLY_HEADS.name == "FLLIPER_FORMHP_HOST_ONLY_HEADS"
