# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224: one conversation of Mistral Large 5 through the scheduler's own parts AND the model's rounds on three cards -- a prompt, its answer round
by round, two follow-up questions read in wide rounds beside a state that has to be kept, each answer's first token out before the prefix tree hears of it.

Real on top of test_ml5_whole_round_1224 (the model's blocks, the experts' windows on the host, both partners and the CPU, the commit): the server's own CLASSES from the worker down to the recordings
(formhp_ml5_server_1224: EAGLEWorkerV2, TpModelWorker, ModelRunner, DecodeCudaGraphRunner, ForwardBatch, the logits processor), the requests and their batch (``Req.init_next_round_input``,
``ScheduleBatch.prepare_for_extend`` with the tracked states), the prefix tree with the operation's settings (EAGLE keys, extra_buffer) over the model's own state and K / V pools, both result functions and
the streamer with FORMHP-OUTPUT-FIRST (pd-v100's rig of 23.12.).
Not real: the card; the drafter's model (the accepted tokens are given)."""
from __future__ import annotations

import json
import os
import sys
import types
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "models"), os.path.join(os.path.dirname(HERE), "mem_cache")]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_ml5_server_1224 as S  # noqa: E402
import test_formhp_output_first_1223 as OF  # noqa: E402
import test_ml5_whole_round_1224 as W  # noqa: E402
from test_formhp_ankerlimit_1110 import _d_env  # noqa: E402
from test_ml5_whole_round_1224 import cards, experts, fabric_window_pointers, sim  # noqa: E402,F401 -- fixtures
from flliper.srt import formhp_detach  # noqa: E402
from flliper.srt import formhp_pf2b_switches  # noqa: E402
from flliper.srt.managers.overlap_utils import resolve_forward_inputs  # noqa: E402
from flliper.srt.managers.schedule_batch import Req, ScheduleBatch  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as urc  # noqa: E402
from flliper.srt.mem_cache.allocator import TokenToKVPoolAllocator  # noqa: E402
from flliper.srt.mem_cache.cache_init_params import CacheInitParams  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import CaptureHiddenMode  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.srt.speculative import formhp_short_read as SR  # noqa: E402
from flliper.srt.speculative import formhp_short_read_check as CK  # noqa: E402
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.test.triton_interpret import interpreted_kernels  # noqa: E402

register_cpu_ci(est_time=3600, suite="stage-a-test-cpu")
CTX = 256                                                                        # (the operation tracks a state every 64 rows)


@pytest.fixture(scope="module")
def model():
    return W.build(CTX, extra=True, seats=8)


class Tree:
    """The operation's tree over the model's pools (what ``_Op`` is over small ones in pd-v100's rig)."""

    def __init__(self, e, monkeypatch, args):
        monkeypatch.setattr(urc, "_PDFLIP_END_ANCHOR", False)
        _d_env(monkeypatch)
        self.pool = e.r2t
        self.allocator = TokenToKVPoolAllocator(size=e.pool.size, dtype=W.BF, device="cpu", kvcache=e.pool, need_sort=False)
        params = CacheInitParams(req_to_token_pool=self.pool, token_to_kv_pool_allocator=self.allocator, page_size=1, disable=False, tree_components=(ComponentType.FULL, ComponentType.MAMBA),
                                     enable_mamba_extra_buffer=True, is_eagle=True)
        self.cache = urc.UnifiedRadixCache(params=params)

    def req(self, rid, prompt):
        r = Req(rid=rid, origin_input_text="", origin_input_ids=array("q", prompt), sampling_params=SamplingParams(temperature=0, max_new_tokens=8))
        r.output_ids, r.swa_uuid_for_lock, r.extra_key = array("q"), None, None
        r.init_next_round_input(self.cache)
        r.cache_protected_len = len(r.prefix_indices)
        self.cache.inc_lock_ref(r.last_node)
        r.set_extend_range(len(r.prefix_indices), len(prompt))
        return r


class Talk(OF.World):
    """pd-v100's rig -- the real result functions and the real streamer -- with the model behind it, on the server's own classes (formhp_ml5_server_1224)."""

    def __init__(self, e, monkeypatch, hooks):
        self.args = S.server_args()
        monkeypatch.setattr(OF, "_Op", lambda mp, end_mark: Tree(e, mp, self.args))
        super().__init__(monkeypatch, on=True)
        self.proc.server_args.speculative_algorithm = "EAGLE"
        self.e, self.mp = e, monkeypatch
        self.runner = S.rank(e, monkeypatch, hooks=hooks, args=self.args)
        self.w = S.worker(self.runner, e, self.alloc)
        self.recorder = self.runner.decode_cuda_graph_runner.backend
        real = SR._commit

        def commit_on_a_card(*a):
            with interpreted_kernels(), W.C.on_a_card():
                real(*a)

        monkeypatch.setattr(SR, "_commit", commit_on_a_card)

    def prompt(self, r):
        """The scheduler's batch of this request, the worker's forward (in rounds where that is allowed), the result. -> (cached rows, new rows, the recordings its rounds launched)"""
        b = r.batch = ScheduleBatch.init_new([r], self.pool, self.alloc, self.cache, self.runner.model_config, True, SpeculativeAlgorithm.EAGLE)
        b.prepare_for_extend()
        resolve_forward_inputs(b, types.SimpleNamespace(spec_algo=SpeculativeAlgorithm.EAGLE, _resolve_spec_extras=lambda batch: None))      # (the drafter's own inputs)
        b.capture_hidden_mode = CaptureHiddenMode.FULL                           # (EAGLEWorkerV2.forward_batch_generation, in front of the target's forward)
        self.recorder.launched.clear()
        res = SR.forward(self.w, b, self.w.target_worker.forward_batch_generation)
        assert res.logits_output.hidden_states.shape[0] == b.extend_lens[0] and res.logits_output.mm_input_embeds is None and tuple(res.next_token_ids.shape) == (1,)
        b.seq_lens_kept = b.seq_lens.clone()
        self.proc.process_batch_result_prefill(b, res)
        return b.prefix_lens[0], b.extend_lens[0], [(k.size, k.variant_label) for k in self.recorder.launched]

    def answer(self, r, accept):
        """Verify rounds of four rows; the drafts behind the accepted ones are wrong. -> the tokens"""
        rounds = SR._rounds_of(self.w)
        for n in accept:
            at = int(r.kv_committed_len)
            assert at == len(r.origin_input_ids) + len(r.output_ids) - 1
            new = [(31 * (at + k) + 5) % 97 for k in range(n)]                    # what the target says behind each accepted row: the next round's first token is the last of them
            toks = torch.tensor([[int(r.output_ids[-1])] + new[:-1] + [96] * (4 - n)])
            cells = self.alloc.alloc(4)
            self.pool.write((r.req_pool_idx, slice(at, at + 4)), cells)
            win = SR._window_batch(r.batch, [0], [at], torch.device("cpu"))
            self.recorder.launched.clear()
            _out, graph = rounds.launch(win, toks)
            assert graph and [(k.size, k.variant_label) for k in self.recorder.launched] == [(1, None)]
            SR._commit(self.w, win, [(0, 0, n)], [[]], 4)
            if n < 4:
                self.alloc.free(cells[n:])
            r.kv_committed_len = r.kv_allocated_len = at + n
            r.set_extend_range(at, at + n)
            r.full_untruncated_fill_ids = array("q", list(r.origin_input_ids) + list(r.output_ids) + new)
            b = types.SimpleNamespace(reqs=[r], return_logprob=False, spec_algorithm=SpeculativeAlgorithm.EAGLE, batch_size=lambda: 1)
            self.proc.process_batch_result_decode(b, types.SimpleNamespace(copy_done=None, routed_experts_output=None, indexer_topk_output=None, logits_output=types.SimpleNamespace(
                customized_info=None, hidden_states=None), next_token_ids=[new], can_run_cuda_graph=True, num_correct_drafts=n - 1, speculative_num_draft_tokens=4, num_block_accept_tokens=None,
                num_cap_tokens=None))
        return list(r.output_ids)


def converse(t, wide):
    """A prompt of 70, seven tokens of answer; 45 new tokens on top (59 rows behind the state at 64), seven of answer; 90 more (the rest is longer than the states lie apart: one is kept on the way), four of
    answer. ``wide`` = rows of the wide round. The first token of every question leaves before the tree has its prompt, and every question resumes at the deepest state there is."""
    text = [(7 * k + 3) % 97 for k in range(CTX)]
    before = [OF._states(t.cache)]

    def ask(rid, prompt, accept):
        r = t.ask(rid, prompt, new=1 + sum(accept))
        n0 = len(t.sent)
        got = t.prompt(r)
        first = t.sent[n0]
        assert first.rids == [rid] and len(first.ids[0]) == 1 and first.states == before[0], "the first token waited for the tree"
        out = t.answer(r, accept)
        assert r.finished() and t.sent[-1].done == [True] and len(out) == 1 + sum(accept)
        before[0] = OF._states(t.cache)
        return got, list(prompt) + out

    launches = lambda n: [(1, f"wide{wide}")] * -(-n // wide)  # noqa: E731
    got, said = ask("a", text[:70], (3, 4))
    assert got == (0, 70, [])                                                    # a prompt that starts here: the pass
    assert 64 in before[0], before[0]
    got, said = ask("b", said + text[70:115], (1, 4, 2))
    assert got == (64, 78 + 45 - 64, launches(59)), (got, dict(SR.STATS), SR._RUN)
    deep = max(before[0])
    got, said = ask("c", said + text[115:205], (4,))
    assert got == (deep, 221 - deep, launches(221 - deep)), (got, deep)
    assert max(before[0]) > deep and max(before[0]) - deep > wide, (before[0], deep)      # .. and kept a state of its own on the way, behind its first round
    assert t.all_back()


@pytest.fixture
def served(monkeypatch):
    """The Form B host alone; an ordinary pass's price unknown, wide rounds asked for."""
    monkeypatch.setattr(formhp_detach, "_HOST_DETACHED", True)
    monkeypatch.setattr(SR, "_RUN", {"launched": False, "off": None})
    monkeypatch.setattr(SR, "COST", types.SimpleNamespace(of=lambda way: 0.0, known=lambda way: True, pass_is_quicker=lambda way, rows, fits: False, note=lambda *a: None, least=lambda *a: None))
    monkeypatch.setenv(SR.WAY_ENV, "wide")
    yield
    assert SR._RUN["off"] is None, SR._RUN["off"]


def test_a_conversation_of_a_small_model(served, monkeypatch):
    """Two MoE blocks whose experts answer in this process: the server's classes, the tree and the rounds."""
    monkeypatch.setattr(W.M.LatentShortcutMoE, "routed_formb", lambda self, latent, ids, w, **k: latent * w.sum(-1, keepdim=True).to(latent.dtype))
    e = W.build(CTX, extra=True, pattern="M-*EME", latent=64, seats=8)
    hooks = types.SimpleNamespace(max_rows=32, capture_mark=lambda s: None, before_replay=lambda: None, after_replay=lambda: None)
    converse(Talk(e, monkeypatch, hooks), 32)


def test_a_conversation(served, cards, model, experts, monkeypatch):  # noqa: F811
    """The model on its three cards, every new part of the state on: every ROUND goes over the cards. (A prompt pass, and the recordings, have the experts in this process: how a pass uses the cards is no matter of
    this path, and the exchange of this world has no wider window than a round.)"""
    c = cards(True, True, True)
    rounds, box = W.M.LatentShortcutMoE.routed_formb, {}

    def routed(self, latent, ids, w, **k):
        if "talk" in box and box["talk"].recorder.live:
            return rounds(self, latent, ids, w, **k)
        return experts.sum(self.formb_ordinal % 2, ids, latent, w.float()).to(latent.dtype).float()

    monkeypatch.setattr(W.M.LatentShortcutMoE, "routed_formb", routed)
    t = Talk(model, monkeypatch, c.graph)
    box["talk"] = t
    monkeypatch.setattr(W.Cards, "live", property(lambda self: t.recorder.live, lambda self, v: None), raising=False)      # (the runner's launch says when the kernels of a recorded round run)
    c.ran.clear()
    with W.watched(experts) as seen:
        converse(t, 32)
    assert not c.world.errors, c.world.errors
    assert {4, 32} <= set(c.ran), set(c.ran)                                     # (the host's windows: rounds of four rows, wide ones)
    worst = max(seen, key=lambda x: x[2])
    print("WINDOWS", len(seen), "worst", worst)
    assert worst[2] < 5e-3, worst


def test_the_comparison_on_the_servers_classes(served, monkeypatch, caplog, tmp_path):
    """The same conversation, every follow-up read four ways (formhp_short_read_check): in rounds, the pass in two pieces, the pass, the pass that answers -- on the real runner, pools and output head, in the
    server's BF16. Here nothing is disturbed (no card, the experts answer in this process), so each way gives the pass's rows, K/V, keys and states: over two and over five wide rounds, their borders included.
    (Its first run found the rig's rounds without cells: their K/V went to cell 0, and nothing else had said so.)"""
    monkeypatch.setattr(W.M.LatentShortcutMoE, "routed_formb", lambda self, latent, ids, w, **k: latent * w.sum(-1, keepdim=True).to(latent.dtype))
    monkeypatch.setenv(SR.ENV, "0")                                              # (nobody is answered in rounds)
    monkeypatch.setenv(SR.CHECK_ENV, "99")
    monkeypatch.setattr(SR, "_CHECKED", {"asked": "", "left": 0})
    monkeypatch.setattr(CK, "VERDICT", CK.Verdict())
    monkeypatch.setattr(formhp_pf2b_switches, "path", lambda: str(tmp_path / "switches.json"))
    e = W.build(CTX, extra=True, pattern="M-*EME", latent=64, seats=8)
    hooks = types.SimpleNamespace(max_rows=32, capture_mark=lambda s: None, before_replay=lambda: None, after_replay=lambda: None)
    with caplog.at_level("INFO"):
        converse(Talk(e, monkeypatch, hooks), 32)
    said = [r.getMessage() for r in caplog.records if " CHECK " in r.getMessage()]
    assert [x.split(" CHECK ")[1].split(" ")[0] for x in said] == ["rounds", "pieces", "again", "VERDICT"] * 2, said
    files = [json.load(open(tmp_path / "short-read-check" / f)) for f in sorted(os.listdir(tmp_path / "short-read-check"))]
    assert [(f["rows"], len(f["borders"].split())) for f in files] == [([59], 2), ([157], 5)]
    for f in files:
        for name, w in f["ways"].items():
            worst = {k: max(max(x) for x in (w[k] if k != "hidden" else [w[k]])) for k in ("hidden", "kv", "keys", "states")}
            assert sum(w["other"]) == 0 and max(worst.values()) < 1e-4, (f["rows"], name, worst)
