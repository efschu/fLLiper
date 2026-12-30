# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224: WHOLE decode rounds and a whole follow-up question of Mistral Large 5 on the Form B host, every new part of the state at once, with the values THIS model delivers --
c26 died in its first decode round because a window's shared part answers None here (formhp_window_one: ``out += None``), and no test had ever run the kernel's call from this model's block.

What is real: the model's blocks in BF16 (GDP mixers on the state pool, sparse MQA on the K / V pool, the hybrid backend, the router, the forked block of a recorded round -- its thunk returns nothing), 28 MoE
blocks, experts of the model's own size (768 -> 4096 -> 768, MXFP4 in the arena's Marlin form, ten a row), the host's window program (formhp_graph_window) and its exchange kernels, both partners' recorded
programs (formhp_peer_graph) with theirs and ``CudaPeerKernels.put``, the door and the CPU tier, MarlinTierExperts and marlin_masked_moe with FORMHP-WINDOW-ONE in front, the commit
(update_mamba_state_after_mtp_verify), formhp_short_read with the wide round.
What is not: the card. The exchange kernels run in the host simulation (their own bodies), the experts' kernel computes the same sum in FP32 (its own code: test_v100_window_one_1223), so nothing here times or
overlaps anything.

The measure: every window's sum, as the model takes it over, against the sum over all of the model's experts in one process -- whoever's card they live on --, of the rows that window was given. (The hidden
rows of two runs say nothing: 56 blocks of random weights make one part in 500 of difference a different answer.)"""
from __future__ import annotations

import contextlib
import dataclasses
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "models")]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_wide_round_case_1223 as C  # noqa: E402
import nc_ref as R  # noqa: E402
import test_formhp_construct_wp11b as cw  # noqa: E402
import test_formhp_peergraph_1026 as tp  # noqa: E402
import test_formhp_short_read_1223 as SRT  # noqa: E402
import test_mistral_large_5_1219 as ML5T  # noqa: E402
import test_v100_own_precision_1223 as OP  # noqa: E402
import test_v100_window_one_1223 as WT  # noqa: E402
from test_formhp_peergraph_1026 import fabric_window_pointers, sim  # noqa: E402,F401 -- fixtures
from test_formhp_short_read_1223 import _env as short_read_env  # noqa: E402,F401 -- fixture: the parts of a round the card computes (the draft tree, the cells), an ordinary pass's price unknown
from flliper.jit_kernel import experts_window_w4a16 as K1  # noqa: E402
from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_graph_window as gw  # noqa: E402
from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.expfmt import entry as EF  # noqa: E402
from flliper.srt.expfmt.formats import grouped as G  # noqa: E402
from flliper.srt.expfmt.loaders import mxfp4 as MX  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_marlin_grouped as mg  # noqa: E402
from flliper.srt.layers.moe import formhp_window_one as W1  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layouts as LAY  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.srt.managers.schedule_batch import Req, ScheduleBatch  # noqa: E402
from flliper.srt.model_executor import forward_batch_info as FB  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.srt.speculative import eagle_worker_v2 as EW  # noqa: E402
from flliper.srt.speculative import formhp_short_read as SR  # noqa: E402
from flliper.srt.speculative import formhp_wide_round as WR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3600, suite="stage-a-test-cpu")
L, E, TOPK, LAT, INNER, ROWS, CTX, BF = 28, 16, 10, 768, 4096, 32, 128, torch.bfloat16
#: how long one card waits for another one's word. Nothing computes on a card here: a recorded round takes minutes on a test box that does other work beside it, and with 120 s these tests had never come to their end
DEADLINE_S = 1800.0
#: 40 blocks as the model has them in kind: a dense one in front, then an attention block for every three GDP blocks, all with experts
PATTERN = "M-" + "*EMEMEME" * 7


# -- the experts ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Kit:
    """Two sets of experts of the model's size (even and odd MoE blocks), and per tier the arena that holds its share."""

    def __init__(self):
        self.sets = [WT.Experts((LAT, INNER, 0, 1), E, seed=s) for s in (5, 6)]
        for x in self.sets:                                                      # (the sums a row makes of ten of them stay near one)
            x.d1, x.d2 = x.d1.float(), x.d2.float()
        self.home = {}

    def arena(self, layer, experts):
        x = self.sets[layer % 2]
        at = torch.tensor(experts)
        b = LAY.MarlinExpertBlock(w13=x.w1[at], w2=x.w2[at], s13=x.s1[at].view(torch.float8_e8m0fnu), s2=x.s2[at].view(torch.float8_e8m0fnu), fmt=EF.current().name)
        self.home[b.w13.data_ptr()] = (layer % 2, list(experts))
        return b

    def sum(self, which, ids, x, w, of=None):
        """Every row's weighted sum over its places with ids >= 0, FP32. ``of``: the experts behind the ids (an arena's slots)."""
        out, k = torch.zeros((x.shape[0], LAT)), self.sets[which]
        for i in torch.unique(ids[ids >= 0]).tolist():
            r, j = torch.nonzero(ids == i, as_tuple=True)
            e = i if of is None else of[i]
            y = x[r].float() @ k.d1[e].t()
            out.index_add_(0, r, (torch.relu(WT.CLAMP * torch.tanh(y / WT.CLAMP)) ** 2 @ k.d2[e].t()) * w[r, j].float()[:, None])
        return out


@pytest.fixture(scope="module")
def experts():
    return Kit()


# -- the model ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def model():
    """On the state's pool as it is in service: slots and rows in one piece each, garbage between them (FORMHP-ONE-PIECE)."""
    from flliper.srt import formhp_statecache as S
    from test_ml5_model_on_one_piece_1228 import in_one_piece

    kept = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(S, "born_pool", in_one_piece(kept))
        e = build(CTX)
    assert len(kept) == 1 and not e.r2t.mamba_pool.mamba_cache.temporal[0].is_contiguous()
    e.r2t.mamba_pool.mamba_cache.temporal.zero_(), e.r2t.mamba_pool.mamba_cache.conv[0].zero_()
    for r in range(1, 6):
        e.r2t.req_index_to_mamba_index_mapping[r] = r + 3
        e.r2t.req_to_token[r] = 140 * r + 7 + torch.arange(CTX, dtype=e.r2t.req_to_token.dtype)
    g = torch.Generator().manual_seed(7)
    e.tokens = {r: torch.randint(0, 97, (CTX,), generator=g) for r in (1, 2)}
    return e


def build(ctx, extra=False, pattern=PATTERN, latent=LAT, seats=6):
    """The model on pools of its own: ``ctx`` rows a request, ``extra`` = the operation's pool of tracked states, ``seats`` requests at once."""
    from flliper.srt.configs.mamba_utils import Mamba2StateDType
    from flliper.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend
    from flliper.srt.layers.attention.linear.gdp_backend import GDPAttnBackend
    from flliper.srt.layers.attention.sparse_mqa_backend import SparseMqaAttnBackend
    from flliper.srt.mem_cache.memory_pool import HybridReqToTokenPool
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import SparseMqaTokenToKVPool

    torch.set_num_threads(4)
    params = R.small_params(pattern=pattern)
    params["moe"].update(num_experts=E, num_experts_per_tok=TOPK, expert_latent_dim=latent, expert_hidden_dim=64)
    params["dsa"].update(topk=ctx)                                               # (every key of so short a context: which of two equal scores a selection takes is nobody's promise)
    cfg, m, _ = ML5T.build(params, R.random_weights(params, seed=11), BF)
    moes = [i for i in m.block_ids if m.blocks[str(i)].spec.ffn == M.FFN_MOE]
    assert pattern != PATTERN or len(moes) == L
    for o, b in enumerate(moes):
        m.blocks[str(b)].moe.formb_ordinal = o
    r2t = HybridReqToTokenPool(size=seats, mamba_size=32 if extra else 12, mamba_spec_state_size=8, max_context_len=ctx, device="cpu", enable_memory_saver=False,
                               cache_params=dataclasses.replace(cfg.mamba2_cache_params, dtype=Mamba2StateDType(conv=BF, temporal=torch.float32)), mamba_layer_ids=cfg.gdp_layer_ids,
                               enable_mamba_extra_buffer=extra, speculative_num_draft_tokens=4, speculative_eagle_topk=1)
    pool = SparseMqaTokenToKVPool(sparse_mqa_index_head_dim=cfg.index_head_dim, size=1024, dtype=BF, page_size=1, head_num=1, head_dim=cfg.head_dim,
                                  full_attention_layer_ids=cfg.full_attention_layer_ids, device="cpu", mamba_pool=r2t.mamba_pool, full_kv_pool_class=None)
    runner = types.SimpleNamespace(device="cpu", is_draft_worker=False, req_to_token_pool=r2t, token_to_kv_pool=pool, model=m, mambaish_config=object(),
                                   server_args=types.SimpleNamespace(speculative_eagle_topk=1, enable_unified_memory=False))
    runner.attn_backend = HybridLinearAttnBackend(SparseMqaAttnBackend(runner), GDPAttnBackend(runner), cfg.full_attention_layer_ids)
    assert R.Cfg.from_params(params).vocab_size >= 97
    return types.SimpleNamespace(cfg=cfg, m=m, r2t=r2t, pool=pool, runner=runner)


def a_pass(e, mode, reqs, starts, lens, tokens, w=0, positions=None, cells=None):
    """One forward of the model on the runtime's pools. -> the final hidden rows"""
    from flliper.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

    pos = torch.cat([a + torch.arange(n) for a, n in zip(starts, lens)]) if positions is None else positions
    cells = torch.cat([e.r2t.req_to_token[r, a:a + n].to(torch.int64) for r, a, n in zip(reqs, starts, lens)]) if cells is None else cells
    fb = ForwardBatch(forward_mode=getattr(ForwardMode, mode), batch_size=len(reqs), input_ids=tokens, req_pool_indices=torch.tensor(reqs), seq_lens=torch.tensor([a + n for a, n in zip(starts, lens)]),
                      out_cache_loc=cells, seq_lens_sum=sum(lens))
    fb.positions, fb.seq_lens_cpu = pos, fb.seq_lens.clone()
    if mode == "EXTEND":
        fb.extend_seq_lens, fb.extend_prefix_lens = torch.tensor(lens), torch.tensor(starts)
        fb.extend_seq_lens_cpu, fb.extend_prefix_lens_cpu = list(lens), list(starts)
        fb.extend_start_loc = torch.tensor([sum(lens[:i]) for i in range(len(lens))])
    if w:
        fb.spec_info = types.SimpleNamespace(draft_token_num=w, retrieve_next_token=None, retrieve_next_sibling=None)
    e.runner.attn_backend.init_forward_metadata(fb)
    with forward_context(ForwardContext(attn_backend=e.runner.attn_backend)):
        streams = e.m.pool_body(tokens, pos, fb, None)
    return e.m.final_hidden(streams) if streams.dim() == 3 else streams


@contextlib.contextmanager
def watched(experts):
    """Every window of the passes inside, against the model's own sum: ten experts a row, FP32, one rounding. -> [(block, rows, relative difference)]"""
    real, seen = M.LatentShortcutMoE.routed_formb, []

    def routed(self, latent, ids, w, **kw):
        y = real(self, latent, ids, w, **kw)
        assert y.isfinite().all() and tuple(y.shape) == tuple(latent.shape), (self.formb_ordinal, y.shape)
        seen.append((self.formb_ordinal, int(latent.shape[0]), ML5T.rel(y.float(), experts.sum(self.formb_ordinal % 2, ids, latent, w.float()))))
        return y

    M.LatentShortcutMoE.routed_formb = routed
    try:
        yield seen
    finally:
        M.LatentShortcutMoE.routed_formb = real


# -- the three cards --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Cards:
    """The host's rank and both partners' of the model in one process, their recorded programs on."""

    def __init__(self, tmp_path, sim, experts, recorded, monkeypatch):
        self.recorded, self.live = recorded, False
        boot = fc.solve_boot_plan(cw.tiny_inputs(tmp_path, hidden=LAT, top_k=TOPK, layers=L, experts=E, caps=tuple(256 * L * s for s in (7, 5, 3))))
        tmap = boot.tier_map()
        at = lambda tier, where: {l: [e for _s, e in sorted((int(where[l, e]), e) for e in range(E) if int(tmap.tier_of[l, e]) == tier)] for l in range(L)}  # noqa: E731
        self.of = {TIER_HOST: at(TIER_HOST, tmap.slot_of), TIER_PEER1: at(TIER_PEER1, tmap.slot_of), TIER_PEER2: at(TIER_PEER2, tmap.slot_of), TIER_CPU: at(TIER_CPU, tmap.cpu_row)}
        assert all(self.of[t][l] for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU) for l in range(L))
        tier = lambda t: fc.MarlinTierExperts(types.SimpleNamespace(blocks={l: experts.arena(l, self.of[t][l]) for l in range(L)}))  # noqa: E731
        self.host_experts, self.asked = tier(TIER_HOST), []

        def door(layer, x, rows, w):
            self.asked.append(layer)
            return experts.sum(layer % 2, rows, x, w, self.of[TIER_CPU][layer])

        self.world = fc.construct_in_process(boot, host_experts=self.host_experts, peer_experts={1: tier(TIER_PEER1), 2: tier(TIER_PEER2)}, cpu_engine=door, door_rows=ROWS, sub_chunk_rows=ROWS,
                                             max_decode_rows=ROWS, deadline_s=DEADLINE_S, swaps=False)
        self.partners = {}
        for r, peer in self.world.peers.items():
            gr = pg.FormhpPeerGraphRuntime(peer, kernels_factory=lambda ep, _l=tp._private_lib(sim, r): OP.RealPut(_l, ep), rows=None)
            gr.classify = lambda layer, ids, _g=gr: tp.ref_classify(_g, layer, ids)
            peer.graph = self.partners[r] = gr
        rt = self.rt = self.world.host.runtime
        state = gw.GraphState("cpu")
        host = type("Host", (tp.SimHostBackend,), {"DONE_NS": 1_800_000_000_000})      # as the partners' own patience: one layer in FP32 takes seconds on a busy machine
        self.graph = rt.graph = gw.FormhpGraphRuntime(rt, host(sim, rt.exchange, rt.cpu_tier, state), state=state, heat=False, capture_mode=lambda: False, capturing=lambda: self.live)
        monkeypatch.setattr(W1, "_capturing", lambda: self.live)
        monkeypatch.setattr(fw, "get_formhp_host_runtime", lambda: rt)
        monkeypatch.setattr(fw, "formhp_active", lambda: True)
        self.world.start_peers()

    @contextlib.contextmanager
    def round(self, prompt=False):
        """What a replay of a recorded round is for the runtime: its bookkeeping around the round's kernels. An eager round, and every prompt's pass, keeps its own."""
        if prompt or not self.recorded:
            yield
            return
        self.graph.before_replay()
        self.live = True
        try:
            yield
        finally:
            self.live = False
        self.graph.after_replay()

    def close(self):
        self.world.stop.set()
        for t in self.world.threads:
            t.join(10.0)
        self.world.host.close()
        assert not self.world.errors, self.world.errors


@pytest.fixture
def cards(tmp_path, sim, experts, monkeypatch):  # noqa: F811
    """``make(one, own, recorded)``: the state's switches, and the experts' kernel in FP32 on the CPU."""
    made, ran = [], []

    def kernel(shape, x, arena, ids, weight, h, counters, out, blocks=0):
        assert shape == K1.Shape(LAT, INNER, False, True, WT.CLAMP) and tuple(h.shape) == (ids.numel(), INNER) and out.dtype == torch.float32 and x.dtype == BF
        ran.append(int(x.shape[0]))
        which, of = experts.home[arena.w13.data_ptr()]
        out.copy_(experts.sum(which, ids, x, weight, of))

    def chain(x, arena, ids, w, plan, workspace, inplace, scaling):
        which, of = experts.home[arena.w13.data_ptr()]
        return experts.sum(which, ids, x, torch.where(ids >= 0, w, torch.zeros_like(w)), of).to(BF)

    monkeypatch.setattr(K1, "run", kernel)
    monkeypatch.setattr(K1, "load", lambda shape: None)
    monkeypatch.setattr(K1, "unfit_device", lambda d: None)
    monkeypatch.setattr(mg, "_old_chain", chain)
    monkeypatch.setattr(mg, "_lean_or_none", lambda *a, **k: None)
    # the process's expert format, as the construction of this model sets it (FORMHP-EXPFMT stages fp4-e2m1:4b/g32/float8_e8m0fnu): the grouped entry of the checkpoint's descriptor, the model's adapter
    monkeypatch.setitem(MX._ML5_KIND, "clamp", WT.CLAMP)
    before = EF._CURRENT, EF._BOOT_ADAPTER
    EF.set_current(G.GROUPED.ops.entry_for(MX.MXFP4_DESC), next(a for a in MX.MXFP4_ADAPTERS if a.name == "ml5-mxfp4"))
    assert EF.current_kind() == WT.RELU2
    monkeypatch.setattr(W1, "race", lambda shape, arenas, places, topk, share, device, chain, rows, *, added, **k: [W1.Cell(r, 50.0, 30.0) for r in rows])

    def make(one, own, recorded):
        W1.reset_for_tests()
        monkeypatch.setenv(W1.ENV, "auto" if one else "0")
        monkeypatch.setenv("FLLIPER_FORMHP_PEER_OWN_PRECISION", str(int(own)))
        c = Cards(tmp_path, sim, experts, recorded, monkeypatch)
        made.append(c)
        c.ran = ran
        if one:
            assert W1.at_construction(c.host_experts, host=True, topk=TOPK, max_rows=ROWS) is True, W1.State.why
        ran.clear()
        return c

    yield make
    for c in made:
        c.close()
    W1.reset_for_tests()
    EF._CURRENT, EF._BOOT_ADAPTER = before


def commit(e, reqs, steps):
    from flliper.test.triton_interpret import interpreted_kernels

    with interpreted_kernels(), C.on_a_card():
        e.runner.attn_backend.update_mamba_state_after_mtp_verify(last_correct_step_indices=torch.tensor(steps), mamba_track_indices=None, mamba_steps_to_track=None, model=e.m)


# -- a follow-up question -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Chain:
    """What formhp_short_read asks of the chain drafter's worker, its target the model above: a verify round is one more round of the three cards. The tree of drafts and the verify itself are the worker's own."""

    def __init__(self, e, around):
        self.e, self.around, self.device, self.rounds = e, around, torch.device("cpu"), []
        self.graphs = g = SRT.Graphs(4)
        self.unembed = torch.randn((int(e.cfg.hidden_size), 97), generator=torch.Generator().manual_seed(2))
        runner = types.SimpleNamespace(**e.runner.__dict__, spec_algorithm=types.SimpleNamespace(is_standalone=lambda: False), decode_cuda_graph_runner=g, is_draft_model_runner=False,
                                       sample=lambda lo, fb: lo.next_token_logits.argmax(-1).to(torch.int32), _maybe_execute_deferred_mamba_cow_and_clear=lambda fb: None)
        self.target_worker = types.SimpleNamespace(model_runner=runner, set_hicache_consumer=lambda i: None, forward_batch_generation=self._target)
        self.token_to_kv_pool_allocator = types.SimpleNamespace(get_kvcache=lambda: e.pool)
        self.topk, self.speculative_num_draft_tokens, self.speculative_num_steps = 1, 4, 3
        self.plan_stream, self.plan_stream_ctx, self.req_to_token_pool = None, contextlib.nullcontext(), e.r2t
        self._verify_forward = types.MethodType(EW.EAGLEWorkerV2._verify_forward, self)
        self.draft_worker = d = types.SimpleNamespace(topk=1, speculative_num_steps=3, speculative_num_draft_tokens=4, device=self.device, _topk1_parents_prealloc=None, tree_mask_mode=0,
                                                      target_worker=self.target_worker)
        d._topk1_chain_meta = types.MethodType(EW.EagleDraftWorker._topk1_chain_meta, d)
        d._finish_draft_tree = types.MethodType(EW.EagleDraftWorker._finish_draft_tree, d)
        g.model_runner, g.max_bs, g.speculative_num_draft_tokens, g.speculative_num_steps, g._wide_active = runner, 8, 4, 3, None
        g.can_run_graph = lambda fb: len(fb.batch.spec_info.draft_token) == len(fb.batch.reqs) * g.num_tokens_per_bs
        g._formhp_wide = WR.Wide(g, ROWS)
        g._formhp_wide.ready = True

    def _target(self, batch=None, forward_batch=None, is_verify=False, skip_attn_backend_init=False):
        assert is_verify, "the prompt pass"
        win, b = forward_batch.batch, len(forward_batch.batch.reqs)
        w, starts = len(win.spec_info.draft_token) // b, win.seq_lens.tolist()
        self.rounds.append((b, w))
        with self.around():
            h = a_pass(self.e, "TARGET_VERIFY", win.req_pool_indices.tolist(), starts, [w] * b, win.input_ids, w=w, cells=win.out_cache_loc)
        return types.SimpleNamespace(can_run_cuda_graph=True, logits_output=types.SimpleNamespace(hidden_states=h, next_token_logits=h.float() @ self.unembed))


def follow_up(c, w, starts, rests, way, monkeypatch, kept=None):
    """The rests of the prompts of the first ``len(rests)`` sessions behind ``starts`` cached rows, as the drafter reads them (formhp_short_read). ``kept`` = (session, rows of its rest, slot): the state to keep"""
    from flliper.test.triton_interpret import interpreted_kernels

    e, real, n = w.e, SR._commit, len(rests)
    monkeypatch.setenv(SR.WAY_ENV, way)
    table, reqs = e.r2t.req_to_token.clone(), []
    for i, (a, k) in enumerate(zip(starts, rests)):
        r = Req(f"r{i}", "", e.tokens[i + 1][:a + k].tolist(), SamplingParams(temperature=0, max_new_tokens=4))
        r.req_pool_idx = i + 1
        r.mamba_last_track_seqlen = a + kept[1] if kept is not None and kept[0] == i else None
        reqs.append(r)
    b = ScheduleBatch(reqs=reqs)
    b.forward_mode, b.device, b.model_config = FB.ForwardMode.EXTEND, torch.device("cpu"), types.SimpleNamespace(vocab_size=97, is_encoder_decoder=False)
    b.prefix_lens, b.extend_lens = list(starts), list(rests)
    b.input_ids = torch.cat([e.tokens[i + 1][a:a + k] for i, (a, k) in enumerate(zip(starts, rests))])
    b.req_pool_indices, b.seq_lens = torch.arange(1, n + 1), torch.tensor([a + k for a, k in zip(starts, rests)])
    b.orig_seq_lens, b.sampling_info = b.seq_lens.to(torch.int32), types.SimpleNamespace(grammars=None)
    b.out_cache_loc = torch.cat([e.r2t.req_to_token[i + 1, a:a + k].to(torch.int64) for i, (a, k) in enumerate(zip(starts, rests))])
    own = e.r2t.get_mamba_indices(b.req_pool_indices).long()                    # (the states stand in the sessions' own slots; the prefix tree would copy its own there first: a pair for every request)
    b.mamba_cow_src_indices = b.mamba_cow_dst_indices = own
    b.mamba_track_indices = torch.tensor([kept[2] if kept is not None and kept[0] == i else 0 for i in range(n)]) if kept is not None else None
    b.mamba_track_mask_cpu = [kept[0] == i for i in range(n)] if kept is not None else None

    def commit_on_a_card(*a):
        with interpreted_kernels(), C.on_a_card():
            real(*a)

    monkeypatch.setattr(SR, "_commit", commit_on_a_card)
    w.rounds.clear()
    try:
        assert SR.refusal(w, b) is None
        lo = SR.forward(w, b, w._target).logits_output
    finally:
        monkeypatch.setattr(SR, "_commit", real)
        e.r2t.req_to_token.copy_(table)                                          # (the next admission writes the row's real cells)
    last = torch.tensor(rests).cumsum(0) - 1                                     # (every new row's hidden state goes on to the drafter; the first token comes from each prompt's last)
    assert lo.hidden_states.shape[0] == sum(rests) and ML5T.rel(lo.next_token_logits, lo.hidden_states[last].float() @ w.unembed) < 1e-5
    return lo


#: the state as it goes into service | the partners round their sums first | the window kernel off (today's chain)
STATES = [(True, True), (True, False), (False, True)]


@pytest.mark.parametrize("recorded", [True, False], ids=["recorded", "eager"])
@pytest.mark.parametrize("one, own", STATES, ids=["one, own precision", "one", "chain"])
def test_as_in_service(one, own, recorded, cards, model, experts, short_read_env, monkeypatch):  # noqa: F811
    """Two prompts; three rounds of both sessions with right and wrong drafts; a follow-up question of 45 new tokens beside the other session (two wide rounds, a state kept inside the first); one of each session
    (9 and 14 tokens: rounds of the drafter's width); a round of both again."""
    e, c = model, cards(one, own, recorded)
    w = Chain(e, c.round)
    states = e.r2t.mamba_pool.mamba_cache
    slot = lambda r: int(e.r2t.req_index_to_mamba_index_mapping[r])  # noqa: E731
    pos = {1: 16, 2: 16}

    def a_round(accept):
        toks = []
        for r in (1, 2):
            t = e.tokens[r][pos[r]:pos[r] + 4].clone()
            t[accept[r]:] = (t[accept[r]:] + 7) % 97                             # the drafts that will be refused
            toks.append(t)
        with c.round():
            a_pass(e, "TARGET_VERIFY", [1, 2], [pos[1], pos[2]], [4, 4], torch.cat(toks), w=4)
        commit(e, [1, 2], [accept[r] - 1 for r in (1, 2)])
        for r in (1, 2):
            pos[r] += accept[r]

    with watched(experts) as seen:
        with c.round(prompt=True):
            a_pass(e, "EXTEND", [1, 2], [0, 0], [16, 16], torch.cat([e.tokens[1][:16], e.tokens[2][:16]]))
        c.ran.clear()
        for k in range(3):
            a_round({1: (1, 3, 4)[k], 2: (4, 1, 2)[k]})
        states.temporal[:, 10] = 0
        before = states.temporal[:, slot(1)].clone()
        follow_up(c, w, [pos[1]], [45], "wide", monkeypatch, kept=(0, 5, 10))
        assert w.rounds == [(1, 32)] * 2
        assert states.temporal[:, 10].abs().sum() > 0 and not torch.equal(states.temporal[:, 10], before) and not torch.equal(states.temporal[:, 10], states.temporal[:, slot(1)])
        pos[1] += 45
        follow_up(c, w, [pos[1], pos[2]], [9, 14], "own", monkeypatch)
        assert w.rounds == [(1, 4)] + [(2, 4)] * 3
        pos[1], pos[2] = pos[1] + 9, pos[2] + 14
        a_round({1: 2, 2: 3})
    assert not c.world.errors, c.world.errors
    rows = [32] + [8] * 3 + [32] * 2 + [4] + [8] * 3 + [8]
    assert [(l, n) for l, n, _d in seen] == [(l, n) for n in rows for l in range(L)]
    worst = max(seen, key=lambda x: x[2])
    print("WINDOWS", len(seen), "worst", worst, "mean", sum(x[2] for x in seen) / len(seen))
    assert worst[2] < 5e-3, worst                                                # four partial sums rounded to BF16 each, and their sum: 2 to 3 parts in 1 000. One expert of ten missing: 100 and more
    assert c.asked and bool(c.ran) == one and (not one or {4, 8, ROWS} <= set(c.ran))
    want = {torch.float32} if one and own else {BF}
    for g in c.partners.values():
        assert {d for _l, d in g.kernels.sent} == want
    assert all(torch.isfinite(x).all() for x in (states.temporal, states.conv[0]))
