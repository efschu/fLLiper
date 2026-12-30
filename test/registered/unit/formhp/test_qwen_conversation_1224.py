# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224: a follow-up question of the Qwen in wide rounds, on the server's own classes and the model's own modules (formhp_qwen_server_1224): linear attention with the ring of
records, sparse attention with its compressed keys and the group that stays open, per-layer embeddings with their history, hyper connections, experts with a shared one -- in FP32, where no rounding hides anything.

* read in rounds of 64 rows, in rounds of the drafter's 8, by the prompt pass, whole and in two pieces: every row the same, also behind a round's border, a state kept inside a round included;
* the index keys against what they stand for -- the mean of the four rows that are there in the end, normed, turned to the group's place: after rounds, after rounds of drafts taken and refused, after a long
  prompt in several passes whose end lies inside a group."""
from __future__ import annotations

import json
import os
import sys
import types
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "mem_cache")]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
import torch  # noqa: E402

import formhp_qwen_server_1224 as Q  # noqa: E402
import formhp_server_rig_1224 as S  # noqa: E402
from test_formhp_ankerlimit_1110 import _d_env  # noqa: E402
from flliper.srt import formhp_detach, formhp_pf2b_switches  # noqa: E402
from flliper.srt.layers.attention import qwen_sparse_attn_backend as QB  # noqa: E402
from flliper.srt.layers.attention.linear.kernels import gdn_triton  # noqa: E402
from flliper.srt.layers.attention.qsa import qsa_indexer as QI  # noqa: E402
from flliper.srt.managers.overlap_utils import resolve_forward_inputs  # noqa: E402
from flliper.srt.managers.schedule_batch import Req, ScheduleBatch  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as urc  # noqa: E402
from flliper.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator  # noqa: E402
from flliper.srt.mem_cache.cache_init_params import CacheInitParams  # noqa: E402
from flliper.srt.mem_cache.common import release_kv_cache  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch, ForwardMode  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.srt.speculative import formhp_short_read as SR  # noqa: E402
from flliper.srt.speculative import formhp_short_read_check as CK  # noqa: E402
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.test.triton_interpret import interpreted_kernels  # noqa: E402

register_cpu_ci(est_time=900, suite="stage-a-test-cpu")
CTX, PAGE = 512, 64
TEXT = [(7 * k + 3) % 127 + 1 for k in range(CTX)]


class Talk:
    """The scheduler's side: the operation's tree over the model's pools, its requests and batches; the worker's forward."""

    def __init__(self, monkeypatch):
        monkeypatch.setattr(urc, "_PDFLIP_END_ANCHOR", False)
        _d_env(monkeypatch)
        monkeypatch.setenv("FLLIPER_FORMHP", "0")                                # (the experts answer in this process; the windows over the cards see the rows of a round with every seat in use)
        monkeypatch.setattr(formhp_detach, "_HOST_DETACHED", True)
        monkeypatch.setattr(SR, "_RUN", {"launched": False, "off": None})
        monkeypatch.setattr(SR, "COST", types.SimpleNamespace(of=lambda way: 0.0, known=lambda way: True, pass_is_quicker=lambda way, rows, fits: False, note=lambda *a: None, least=lambda *a: None))
        self.mp, cfg, self.have = monkeypatch, Q.config(), {}
        a = S.args(PAGE, page_size=PAGE, speculative_algorithm="DFLASH", speculative_num_steps=1, speculative_eagle_topk=1, speculative_num_draft_tokens=Q.W)
        S.one_process(a, cfg)
        self.r2t, self.kv = Q.pools(cfg, CTX, page=PAGE)
        self.alloc = PagedTokenToKVPoolAllocator(self.kv.size, page_size=PAGE, dtype=torch.bfloat16, device="cpu", kvcache=self.kv, need_sort=False)
        self.tree = urc.UnifiedRadixCache(params=CacheInitParams(req_to_token_pool=self.r2t, token_to_kv_pool_allocator=self.alloc, page_size=PAGE, disable=False,
                                                                 tree_components=(ComponentType.FULL, ComponentType.MAMBA), enable_mamba_extra_buffer=True, is_eagle=False))
        hooks = types.SimpleNamespace(max_rows=64, capture_mark=lambda s: None, before_replay=lambda: None, after_replay=lambda: None)
        self.runner = S.rank(monkeypatch, model=Q.served(cfg, Q.model(cfg)), config=cfg, r2t=self.r2t, pool=self.kv, backend=Q.backend(cfg), a=a, algorithm=SpeculativeAlgorithm.DFLASH, hooks=hooks)
        self.w, self.recorder = Q.worker(self.runner), self.runner.decode_cuda_graph_runner.backend
        real = SR._commit

        def commit_on_a_card(*x):
            with interpreted_kernels(), S.C.on_a_card():
                real(*x)

        monkeypatch.setattr(SR, "_commit", commit_on_a_card)
        # the card's own way to the places of a round's keys: two Triton kernels over the requests' lengths. (The backend's other one, for a pool on no card, goes by the host's bound of the lengths: it is ahead of
        # them in every round of the server, and the keys of a group land where another's belong.)
        monkeypatch.setattr(QB.QwenSparseAttnBackend, "_can_replay_with_gpu_kernels", lambda self, metadata, seq_lens: True)
        monkeypatch.setattr(gdn_triton, "chunk_gated_delta_rule", Q.prompt_rule)

    def ask(self, rid, prompt, way):
        """The scheduler's batch of a prompt, read in rounds of ``way`` (own | wide), by the prompt pass (pass), or by all of them, the pass answering (check). -> what it was and what it left behind"""
        r = Req(rid=rid, origin_input_text="", origin_input_ids=array("q", prompt), sampling_params=SamplingParams(temperature=0, max_new_tokens=8))
        r.output_ids, r.swa_uuid_for_lock, r.extra_key = array("q"), None, None
        r.init_next_round_input(self.tree)
        r.cache_protected_len = len(r.prefix_indices)
        self.tree.inc_lock_ref(r.last_node)
        r.set_extend_range(len(r.prefix_indices), len(prompt))
        b = r.batch = ScheduleBatch.init_new([r], self.r2t, self.alloc, self.tree, self.runner.model_config, True, SpeculativeAlgorithm.DFLASH)
        b.prepare_for_extend()
        resolve_forward_inputs(b, types.SimpleNamespace(spec_algo=SpeculativeAlgorithm.DFLASH, _resolve_spec_extras=lambda batch: None))
        b.capture_hidden_mode = CaptureHiddenMode.FULL                           # (DFlashWorkerV2._extend_note_and_capture)
        self.recorder.launched.clear()
        self.mp.setenv(SR.WAY_ENV, way if way in ("own", "wide") else "wide")
        self.mp.setenv(SR.ENV, "0" if way in ("pass", "check") else "-1")
        self.mp.setenv(SR.CHECK_ENV, "99" if way == "check" else "0")
        if b.prefix_lens[0] or way == "pass":
            res = SR.forward(self.w, b, self.w.forward_extend_target)
        else:
            res = SR.read(self.w, b)                                             # (the first prompt: its slot is cleared as a pass would, the rounds do the rest)
        assert SR._RUN["off"] is None, SR._RUN["off"]
        own = self.r2t.translate_mamba_indices(self.r2t.get_mamba_indices(b.req_pool_indices.long()).long())
        kept = [slot.reshape(-1).long() for ks in SR._kept(b) for _o, slot in ks]
        lo, whole = res.logits_output, b.out_cache_loc.long()[3::4] // 4         # (a key a group of four rows, in the order of the prompt: two requests have their pages in different places)
        left = [lo.next_token_logits.float().log_softmax(-1).clone(), lo.hidden_states.clone(), *SR._seen(self.w, own, self.r2t.translate_mamba_indices(torch.cat(kept)) if kept else None, b.out_cache_loc.long())[:3],
                [k[whole].clone() for k in self.kv.qsa_compressed_k_buffer_pool]]
        assert all(x.isfinite().all() and x.abs().max() > 0 for x in left[:2])
        return types.SimpleNamespace(cached=b.prefix_lens[0], new=b.extend_lens[0], launched=[(k.size, k.variant_label) for k in self.recorder.launched], res=res, req=r, left=left, kept=len(kept))

    def rounds(self, r, at, taken):
        """Decode rounds of 8 rows behind row ``at``: of each so many rows stand, the others are refused drafts. -> the row behind the last one"""
        page = PAGE * (at // PAGE)
        first = self.r2t.req_to_token[r.req_pool_idx, page]                      # (the rest of its last page is the request's own: a round's preparation puts these cells into the table)
        self.r2t.req_to_token[r.req_pool_idx, page:page + PAGE] = first + torch.arange(PAGE, dtype=first.dtype)
        end = page + PAGE
        for n in taken:
            if at + Q.W > end:
                self.r2t.write((r.req_pool_idx, slice(end, end + PAGE)), self.alloc.alloc(PAGE))
                end += PAGE
            win = SR._window_batch(r.batch, [0], [at], torch.device("cpu"))
            SR._rounds_of(self.w).launch(win, torch.tensor([[TEXT[at + k] if k < n else 126 - k for k in range(Q.W)]]))
            SR._commit(self.w, win, [(0, 0, n)], [[]], Q.W)
            at += n
        return at

    def finish(self, r, token):
        """The answer is one token; the prompt's rows and its kept state go to the tree."""
        self.tree.cache_unfinished_req(r)
        r.output_ids = array("q", [token])
        r.full_untruncated_fill_ids = array("q", list(r.origin_input_ids) + [token])
        release_kv_cache(r, self.tree)

    def drop(self, r):
        """It never was: its rows and slots go back, nothing goes to the tree."""
        release_kv_cache(r, self.tree, is_insert=False)


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


class Truth:
    """What the index keys have to be: of every row of a forward the key as the layer hands it over and its place on the rotary table, by the request's row and position; a group's key by the layer's own three steps
    (mean, norm, rotation) over the rows that STAND in the end: what a round of refused drafts wrote is written over by the round that puts the real rows there."""

    def __init__(self, t, monkeypatch):
        self.rows, self.t, real = {}, t, QI.QSAIndexer.update_key_state_and_compress

        def seen(ix, token_k, logical_positions, rope_positions, metadata, **kw):
            self.ix = ix
            real(ix, token_k, logical_positions, rope_positions, metadata, **kw)
            req, n = metadata.req_pool_indices.tolist(), int(token_k.shape[0])
            if metadata.compress_member_rows is not None:                        # (a pass names its requests, not its rows' requests: one request here)
                (one,) = req
                req = [one] * n
            assert len(req) == n
            pos = (metadata.sequence_lengths - 1).tolist() if metadata.is_cuda_graph else logical_positions.tolist()
            rope = rope_positions if rope_positions.ndim == 1 else rope_positions[0]
            for i, (r, p) in enumerate(zip(req, pos)):
                self.rows[(r, p)] = (token_k[i].clone().float(), int(rope[i]))

        monkeypatch.setattr(QI.QSAIndexer, "update_key_state_and_compress", seen)

    def off(self, slot, start, end):
        """The largest difference of a stored key from what it has to be, over every whole group of rows ``start`` .. ``end`` (the store itself is BF16: some thousandths)."""
        ix, worst = self.ix, 0.0
        for g in range((start + 3) // 4, end // 4):
            rows = [self.rows[(slot, 4 * g + k)] for k in range(4)]
            assert [x[1] for x in rows] == list(range(4 * g, 4 * g + 4)), (g, [x[1] for x in rows])
            pooled = QI.average_pool_qsa_keys(torch.stack([x[0] for x in rows])[None])
            want = ix.normalize_compressed_keys(pooled, ix._rope_from_matrix(torch.full((1, 3), rows[0][1]))).float()
            have = self.t.kv.qsa_compressed_k_buffer_pool[0][int(self.t.r2t.req_to_token[slot, 4 * g + 3]) // 4].float()
            worst = max(worst, float((have.flatten() - want.flatten()).norm() / want.norm()))
        return worst


NAMES = ("log probs", "hidden rows", "states", "kept states", "K / V", "index keys")
off = lambda x, y: {n: SR._rel(a, b)[0] for n, a, b in zip(NAMES, x.left, y.left)}  # noqa: E731


def _same(x, y):
    """Everything two ways leave behind. (The index keys are BF16: a pass takes a group's mean over its own rows, a round over the ring's, stored in BF16 -- a unit in the last place here and there.)"""
    d = off(x, y)
    assert d.pop("index keys") < 1e-2 and max(d.values()) < 1e-4, off(x, y)


def test_a_conversation(monkeypatch, caplog, tmp_path):
    """The prompt, a question, one behind it; the question three times from the same prefix."""
    monkeypatch.setattr(SR, "_CHECKED", {"asked": "", "left": 0})
    monkeypatch.setattr(CK, "VERDICT", CK.Verdict())
    monkeypatch.setattr(formhp_pf2b_switches, "path", lambda: str(tmp_path / "switches.json"))
    t = Talk(monkeypatch)
    whole = t.ask("a0", TEXT[:70], "pass")
    t.drop(whole.req)
    a = t.ask("a", TEXT[:70], "wide")
    assert (whole.new, whole.launched) == (70, []) and (a.cached, a.new, a.launched) == (0, 70, [(1, "wide64")] * 2) and a.res.logits_output.hidden_states.shape == (70, 2 * 64)
    _same(a, whole)
    t.finish(a.req, 5)
    asked = TEXT[:70] + [5] + TEXT[71:200]
    own = t.ask("b0", asked, "own")
    assert (own.cached, own.new, own.launched) == (64, 136, [(1, None)] * 17)
    t.drop(own.req)
    wide = t.ask("b1", asked, "wide")
    assert (wide.cached, wide.new, wide.launched) == (64, 136, [(1, "wide64")] * 3) and wide.kept == own.kept == 1
    t.drop(wide.req)
    _same(wide, own)
    with caplog.at_level("INFO"):
        b = t.ask("b", asked, "check")                                           # every way once more, row by row, and the pass answers
    _same(b, own)
    said = [r.getMessage() for r in caplog.records if " CHECK " in r.getMessage()]
    assert [x.split(" CHECK ")[1].split(" ")[0] for x in said] == ["rounds", "pieces", "again", "VERDICT"], said
    (name,) = os.listdir(tmp_path / "short-read-check")
    for way, w in json.load(open(tmp_path / "short-read-check" / name))["ways"].items():
        assert sum(w["other"]) == 0 and max(max(w["hidden"]), *(max(x) for k in ("kv", "states") for x in w[k])) < 1e-4 and max(w["keys"][0]) < 2e-2, (way, {k: w[k] for k in ("hidden", "keys")})
    kept = b.req.mamba_last_track_seqlen                                         # a state was kept inside the rest
    assert 64 < kept < 200
    t.finish(b.req, 9)
    c = t.ask("c", asked + [9] + TEXT[201:230], "wide")
    assert c.cached == kept and c.launched == [(1, "wide64")] and c.res.logits_output.next_token_logits.isfinite().all()


def test_the_index_keys(monkeypatch):
    """Are they right in SERVICE -- after ordinary rounds with drafts taken and refused, after a long prompt in several passes, behind a question that begins inside a group?"""
    t = Talk(monkeypatch)
    truth = Truth(t, monkeypatch)
    for way in ("pass", "wide", "own"):
        a = t.ask(way, TEXT[:70], way)
        slot = a.req.req_pool_idx
        assert truth.off(slot, 0, 70) < 1e-2, way
        end = t.rounds(a.req, 70, (3, 8, 1, 5, 2, 7, 8, 8, 4, 1, 1, 6, 8, 3, 8))  # rows 70, 71 wait in the request's ring; groups close inside a round, across two, across a page
        assert end == 143 and truth.off(slot, 0, end) < 1e-2, way
        truth.rows[(slot, 100)] = (truth.rows[(slot, 100)][0].roll(1), 100)      # (the measure sees a single wrong row)
        assert truth.off(slot, 0, end) > 1e-2
        t.drop(a.req)

