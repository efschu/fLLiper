# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 FORMHP-SHORT-READ: the short rest of a prompt through the recorded verify rounds is the prompt pass -- the same first token, hidden rows, K/V and recurrent state.

THE MODEL is a small hybrid one that keeps every kind of state the real ones have: a recurrent state a slot (advanced token by token, copied from the cached prefix's snapshot first), K/V in cells the pool
handed out (every row reads all rows before it through req_to_token), rows of refused drafts that are written over. The batch, its requests, the chain's tree and the commit of the states
(commit_mamba_states_after_verify) are the server's own. What only the card can say -- the recorded graph itself -- is the comparison of both ways in the running server (the switch is live)."""
import collections
import contextlib
import copy
import os
import re
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.managers.schedule_batch import Req, ScheduleBatch  # noqa: E402
from flliper.srt.mem_cache.ple_state_pool import NGramPool  # noqa: E402
from flliper.srt.model_executor import forward_batch_info as FB  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.srt import formhp_detach  # noqa: E402
from flliper.srt.model_executor import model_runner as MR  # noqa: E402
from flliper.srt.speculative import dflash_worker_v2 as DW  # noqa: E402
from flliper.srt.speculative import eagle_worker_v2 as EW  # noqa: E402
from flliper.srt.speculative import formhp_df_full as DF  # noqa: E402
from flliper.srt.speculative import formhp_short_read as SR  # noqa: E402
from flliper.srt.speculative import formhp_short_read_check as CK  # noqa: E402
from flliper.srt.speculative import spec_utils as SU  # noqa: E402
from flliper.kernels.ops.speculative import cache_locs as CL  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
INIT_NEW = FB.ForwardBatch.__dict__["init_new"]                                  # the server's own (the fixture puts a double in its place)
V, H, SLOTS, CELLS, LONG = 97, 16, 6, 4000, 700
TRACKS = 2 * SLOTS


class Pool:
    """K/V cells, the table position -> cell, one recurrent state a slot and the snapshots of the cache."""

    def __init__(self):
        self.req_to_token = torch.zeros((SLOTS, LONG), dtype=torch.int64)
        self.kv = torch.full((CELLS, H), 7.0, dtype=torch.float64)
        self.state = torch.full((3 * SLOTS, H), -3.0, dtype=torch.float64)      # SLOTS.. = the cache's snapshots, TRACKS.. = the ones a pass keeps
        self.side = NGramPool(size=3 * SLOTS - 1, context_len=2, eos_token_id=0, device="cpu")      # a real side state of the slots
        self.mamba_pool = types.SimpleNamespace(mamba_cache=types.SimpleNamespace(conv=[], temporal=self.state[None]), _slot_siblings=[self.side])      # (one layer)

    def get_mamba_indices(self, rows):
        return rows

    def translate_mamba_indices(self, slots):
        return slots

    def get_cpu_copy(self, cells):
        return [self.kv[cells].clone()]


def _copies(batch):
    """(from, to) of the states a pass copies in front of its rows: as the scheduler planned them."""
    return [] if batch.mamba_cow_dst_indices is None else list(zip(batch.mamba_cow_src_indices.tolist(), batch.mamba_cow_dst_indices.tolist()))


class Model:
    def __init__(self, pool, W, seed=1):
        g = torch.Generator().manual_seed(seed)
        self.p, self.W = pool, W
        self.emb, self.rec, self.key, self.out = (torch.randn(s, dtype=torch.float64, generator=g) for s in ((V, H), (H, H), (H, H), (H, V)))
        self.inter = None                                                        # the last window's states, [request, step]

    def row(self, slot, pos, tok, state):
        state = torch.tanh(state @ self.rec * 0.4 + self.emb[tok])
        self.p.kv[self.p.req_to_token[slot, pos]] = torch.tanh(self.emb[tok] + 0.01 * pos)
        past = self.p.kv[self.p.req_to_token[slot, :pos + 1]]
        w = torch.softmax(past @ self.key @ state, 0)
        return state, state + w @ past                                           # state, hidden

    # -- the prompt pass, the reference ----------------------------------------------------------------------------------------------------------------
    def prompt_pass(self, batch):
        keep = {} if batch.mamba_track_indices is None else {i: int(t) for i, (t, m) in enumerate(zip(batch.mamba_track_indices.tolist(), batch.mamba_track_mask_cpu)) if m}
        for src, dst in _copies(batch):
            self.p.state[dst] = self.p.state[src]
        hid, logits, at = [], [], 0
        for r, slot, pre, n in zip(batch.reqs, batch.req_pool_indices.tolist(), batch.prefix_lens, batch.extend_lens):
            s = self.p.state[slot].clone()
            for k in range(n):
                s, h = self.row(slot, pre + k, int(batch.input_ids[at + k]), s)
                hid.append(h)
                if len(logits) in keep and pre + k + 1 == r.mamba_last_track_seqlen:
                    self.p.state[keep[len(logits)]] = s
            self.p.state[slot] = s
            logits.append(hid[-1] @ self.out)
            at += n
        return torch.stack(hid), torch.stack(logits)

    # -- a recorded round ------------------------------------------------------------------------------------------------------------------------------
    def window(self, win):
        tok, b = win.spec_info.draft_token.reshape(-1).tolist(), len(win.reqs)
        assert len(tok) == b * self.W and win.spec_info.draft_token_num == self.W
        assert win.spec_info.positions.tolist() == [p + k for p in win.seq_lens.tolist() for k in range(self.W)]
        hid, self.inter = torch.zeros((b * self.W, H), dtype=torch.float64), torch.zeros((b, self.W, H), dtype=torch.float64)
        for n, (slot, pos) in enumerate(zip(win.req_pool_indices.tolist(), win.seq_lens.tolist())):
            s = self.p.state[slot].clone()
            for k in range(self.W):
                s, hid[n * self.W + k] = self.row(slot, pos + k, tok[n * self.W + k], s)
                self.inter[n, k] = s
        self.slots = win.req_pool_indices.tolist()
        return hid, hid @ self.out


class Backend:
    max_context_len = LONG

    def __init__(self, model):
        self.m = model

    def get_verify_buffers_to_fill_after_draft(self):
        return None, None

    def update_mamba_state_after_mtp_verify(self, last_correct_step_indices, mamba_track_indices, mamba_steps_to_track, model):
        """As hybrid_linear_attn_backend's: the state behind each row's step into its slot, and behind its track step (-1 = none) into the track slot."""
        p, m = self.m.p, self.m
        for n, k in enumerate(last_correct_step_indices.tolist()):
            assert 0 <= k < m.W
            p.state[m.slots[n]] = m.inter[n, k]
        for n, k in enumerate(mamba_steps_to_track.tolist() if mamba_track_indices is not None else ()):
            if k >= 0:
                p.state[int(mamba_track_indices[n])] = m.inter[n, k]


class Graphs:
    """decode_cuda_graph_runner: which rounds are recorded, and the one place where a pending self-test of the C++ rounds rewrites a round's inputs (formhp_df_full.active_for)."""
    capture_bs = list(range(1, 9))

    def __init__(self, W):
        self.num_tokens_per_bs, self.loaded = W, 0

    def can_run_graph(self, fb):
        return True

    def load_batch(self, fb):
        assert DF.active_for(self) is None
        self.loaded += 1


def rope_check(runner):
    """The runner's own rotary check (ModelRunner), with the margin the operation gives it."""
    runner._rope_lazy_batch_margin = 3 * 4 * 2 + 64
    runner._ensure_rope_cache_for_batch = types.MethodType(MR.ModelRunner._ensure_rope_cache_for_batch, runner)


class Worker:
    """What formhp_short_read asks of the two speculative workers; the functions of theirs it calls are the real ones (the chain's tree and its whole verify, the block's verify input)."""

    def __init__(self, model, W, block):
        self.m, self.device = model, torch.device("cpu")
        backend = Backend(model)
        self.graphs = Graphs(W)
        runner = types.SimpleNamespace(spec_algorithm=types.SimpleNamespace(is_standalone=lambda: False), decode_cuda_graph_runner=self.graphs, attn_backend=backend, mambaish_config=object(), model=None, war_fastpath_read_done_event="a round's",
                                       sample=lambda lo, fb: lo.next_token_logits.argmax(-1).to(torch.int32), _maybe_execute_deferred_mamba_cow_and_clear=self._cow, req_to_token_pool=model.p)
        rope_check(runner)
        self.passes, self.windows, self.tick = 0, [], lambda what: None
        self.target_worker = tw = types.SimpleNamespace(model_runner=runner, set_hicache_consumer=lambda i: None, forward_batch_generation=self._target)
        runner.token_to_kv_pool, self.token_to_kv_pool_allocator = model.p, None      # (as DFlashWorkerV2 answers: its target's, which nobody hands one)
        if block:
            self.block_size, self._verify_local_vocab_processor = W, lambda: None
            return
        self.topk, self.speculative_num_draft_tokens, self.speculative_num_steps = 1, W, W - 1
        self.plan_stream, self.plan_stream_ctx, self.req_to_token_pool = None, contextlib.nullcontext(), model.p
        self._verify_forward = types.MethodType(EW.EAGLEWorkerV2._verify_forward, self)
        self.draft_worker = d = types.SimpleNamespace(topk=1, speculative_num_steps=W - 1, speculative_num_draft_tokens=W, device=self.device, _topk1_parents_prealloc=None, tree_mask_mode=0, target_worker=tw)
        d._topk1_chain_meta = types.MethodType(EW.EagleDraftWorker._topk1_chain_meta, d)
        d._finish_draft_tree = types.MethodType(EW.EagleDraftWorker._finish_draft_tree, d)

    def _cow(self, fb):
        for src, dst in _copies(fb.batch):
            self.m.p.state[dst] = self.m.p.state[src]

    def _cow_and_target(self, batch):
        """The pass as the runner has it: the prefix's states into the requests' slots, then the rows."""
        self._cow(types.SimpleNamespace(batch=batch))
        return self._target(batch)

    def _target(self, batch=None, forward_batch=None, is_verify=False, skip_attn_backend_init=False):
        if is_verify:
            win, block = forward_batch.batch, hasattr(self, "block_size")
            W = len(win.spec_info.draft_token) // len(win.reqs)
            assert batch is None and skip_attn_backend_init == block and self.graphs.loaded == len(self.windows) + 1
            assert win.forward_mode == FB.ForwardMode.TARGET_VERIFY and win.input_ids.tolist() == win.spec_info.draft_token.tolist() and win.capture_hidden_mode == FB.CaptureHiddenMode.FULL
            assert win.seq_lens_cpu.tolist() == [p + W * block for p in win.seq_lens.tolist()]      # the host's bound each worker plans its rounds with
            assert win.out_cache_loc.tolist() == [int(self.m.p.req_to_token[s, p + k]) for s, p in zip(win.req_pool_indices.tolist(), win.seq_lens.tolist()) for k in range(W)]
            return self._round(win)
        self.passes += 1
        self.tick("pass")
        hid, logits = self.m.prompt_pass(batch)
        return types.SimpleNamespace(by="the pass", logits_output=types.SimpleNamespace(hidden_states=hid, next_token_logits=logits, mm_input_embeds=None), next_token_ids=logits.argmax(-1).to(torch.int32))

    def _round(self, win):
        self.windows.append([(r.rid, p) for r, p in zip(win.reqs, win.seq_lens.tolist())])
        self.tick("window")
        hid, logits = self.m.window(win)
        return types.SimpleNamespace(can_run_cuda_graph=True, logits_output=types.SimpleNamespace(hidden_states=hid, next_token_logits=logits))


def _chain(root, parents, scores, tokens, seq_lens, _sum, topk, steps, W, *_buffers):
    """build_tree_kernel_efficient for one draft a step: the root and its drafts, row by row, at the positions behind ``seq_lens``."""
    b = len(root)
    assert topk == 1 and tokens.shape == (b, W - 1) and parents.shape[0] == b and scores.shape == (b, steps)
    at = (seq_lens.reshape(b, 1) + torch.arange(W)).reshape(-1)
    return None, at, None, None, None, torch.cat([root.reshape(b, 1).to(tokens.dtype), tokens], 1).reshape(-1)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(SR.ENV, raising=False)
    monkeypatch.delenv(SR.CHECK_ENV, raising=False)
    monkeypatch.setattr(SR, "STATS", collections.Counter())
    monkeypatch.setattr(SR, "_CHECKED", {"asked": "", "left": 0})
    monkeypatch.setattr(CK, "VERDICT", CK.Verdict())
    monkeypatch.delenv(CK.LIMIT_ENV, raising=False)
    monkeypatch.setattr(SR, "COST", types.SimpleNamespace(of=lambda way: 0.0, known=lambda way: True, pass_is_quicker=lambda way, rows, fits: False, note=lambda *a: None, least=lambda *a: None))      # (this model's times say nothing)
    monkeypatch.setattr(formhp_detach, "_HOST_DETACHED", True)
    monkeypatch.setattr(SR, "_RUN", {"launched": False, "off": None})
    monkeypatch.setattr(FB.ForwardBatch, "init_new", classmethod(lambda cls, batch, runner: types.SimpleNamespace(batch=copy.copy(batch), mark_forward_metadata_ready=lambda: None, forward_mode=batch.forward_mode,
                                                                                                             seq_lens_cpu=getattr(batch, "seq_lens_cpu", None))))
    monkeypatch.setattr(EW, "build_tree_kernel_efficient", _chain)               # (the card's kernels)
    monkeypatch.setattr(CL, "assign_extend_cache_locs_func", lambda req_pool_indices, req_to_token, start_offset, draft_token_num, **kw:
                        req_to_token[req_pool_indices[:, None], start_offset[:, None] + torch.arange(draft_token_num)].reshape(-1))
    monkeypatch.setattr(SU, "prepare_mamba_track_for_verify", lambda batch: setattr(batch, "mamba_track_indices", torch.full((len(batch.reqs),), 0)))      # (a round's own next slots: not this pass's)
    yield
    assert SR._RUN["off"] is None, "this way ended by itself: " + str(SR._RUN["off"])


def _world(rests, W, prefix=(130, 77, 201), seed=1, keep=()):
    """Requests whose prefixes lie in the cache: cells filled, a snapshot of the state behind them; and two sessions that decode beside them."""
    pool = Pool()
    m, g = Model(pool, W, seed), torch.Generator().manual_seed(100 + seed)
    cell, reqs, cow = 1, [], []
    for i, n in enumerate(rests):
        ids = torch.randint(0, V, (prefix[i] + n,), generator=g).tolist()
        pool.req_to_token[i, :len(ids)] = torch.arange(cell, cell + len(ids))
        cell += len(ids)
        s = torch.zeros(H, dtype=torch.float64)
        for p in range(prefix[i]):
            s, _h = m.row(i, p, ids[p], s)
        pool.state[SLOTS + i] = s
        cow.append((SLOTS + i, i))
        r = Req(f"r{i}", "", ids, SamplingParams(temperature=0, max_new_tokens=4))
        r.req_pool_idx = i
        reqs.append(r)
    for slot in (4, 5):
        pool.req_to_token[slot, :50] = torch.arange(cell, cell + 50)
        cell += 50
    b = ScheduleBatch(reqs=reqs)
    b.forward_mode, b.device, b.model_config = FB.ForwardMode.EXTEND, torch.device("cpu"), types.SimpleNamespace(vocab_size=V, is_encoder_decoder=False)
    b.prefix_lens, b.extend_lens = list(prefix[:len(rests)]), list(rests)
    b.input_ids = torch.tensor([t for r, p in zip(reqs, b.prefix_lens) for t in r.origin_input_ids[p:]], dtype=torch.int64)
    b.req_pool_indices = torch.arange(len(rests), dtype=torch.int64)
    b.seq_lens = torch.tensor([p + n for p, n in zip(b.prefix_lens, rests)], dtype=torch.int64)
    b.orig_seq_lens, b.sampling_info, b.seq_lens_cpu = b.seq_lens.to(torch.int32), types.SimpleNamespace(grammars=None), b.seq_lens.clone()
    b.mamba_cow_src_indices, b.mamba_cow_dst_indices = (torch.tensor([x[k] for x in cow]) for k in (0, 1))
    b.out_cache_loc = torch.cat([pool.req_to_token[i, p:p + n] for i, (p, n) in enumerate(zip(b.prefix_lens, rests))])
    b.mamba_track_indices, b.mamba_track_mask_cpu = torch.arange(TRACKS, TRACKS + len(rests)), [i in keep for i in range(len(rests))]      # what the tree keeps at the prompt's end
    for r in reqs:
        r.mamba_last_track_seqlen = len(r.origin_input_ids)
    return m, b


def _both(rests, W, block=False, **kw):
    a, ba = _world(rests, W, **kw)
    b, bb = _world(rests, W, **kw)
    wa, wb = Worker(a, W, block), Worker(b, W, block)
    ra, rb = wa._target(ba), SR.forward(wb, bb, wb._target)
    return wa, wb, ra, rb


def _same(wa, wb, ra, rb):
    pa, pb = wa.m.p, wb.m.p
    assert torch.allclose(ra.logits_output.next_token_logits, rb.logits_output.next_token_logits, atol=1e-12) and ra.next_token_ids.tolist() == rb.next_token_ids.tolist()
    assert torch.allclose(ra.logits_output.hidden_states, rb.logits_output.hidden_states, atol=1e-12)
    assert torch.allclose(pa.state, pb.state, atol=1e-12)                        # every slot: these requests', the sessions' beside them, the cache's snapshots, the ones this pass keeps
    assert torch.allclose(pa.kv, pb.kv, atol=1e-12)                              # every cell: the prompt's rows as the pass writes them, none behind the end


@pytest.mark.parametrize("block", [False, True], ids=["chain", "block"])
@pytest.mark.parametrize("W", [4, 8])
@pytest.mark.parametrize("n", [8, 9, 15, 16, 17, 25, 63, 64, 65, 224])
def test_one_request_is_the_prompt_pass(n, W, block):
    wa, wb, ra, rb = _both([n], W, block, keep=(0,) if n == 64 else ())
    assert wb.passes == 0 and len(wb.windows) == -(-n // W)
    assert wb.target_worker.model_runner.war_fastpath_read_done_event is None    # the scheduler waits for the whole forward, as behind every pass
    _same(wa, wb, ra, rb)


@pytest.mark.parametrize("block", [False, True], ids=["chain", "block"])
@pytest.mark.parametrize("rests", [[25, 63], [64, 8, 30], [9, 9], [17, 64, 16]])
def test_requests_of_different_lengths_end_together(rests, block):
    wa, wb, ra, rb = _both(rests, 8, block, keep=(1,))
    assert wb.passes == 0 and len(wb.windows) == -(-max(rests) // 8) and len(wb.windows[-1]) == len(rests)
    _same(wa, wb, ra, rb)


@pytest.mark.parametrize("block", [False, True], ids=["chain", "block"])
def test_a_request_with_a_penalty_has_said_what_it_drew(block, monkeypatch):
    """Its rest is read through the window of a round, and only the round behind it counts: the token the prompt drew has been said once, and none of the prompt's. MUTANT: the window writes the seat with its own first
    token, one of the prompt, and the first round finds the seat written."""
    from flliper.srt.speculative import formhp_penalties as pen

    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "1")
    monkeypatch.setitem(pen._ACTIVE, "pool", None)
    counted = pen.install(8, V, "cpu")
    m, b = _world([25, 63], 8)
    for r in b.reqs:
        r.sampling_params.presence_penalty, r.extend_batch_idx = 0.5, 1                # (as prepare_for_extend leaves it)
    w = Worker(m, 8, block)
    drawn = SR.forward(w, b, w._target).next_token_ids
    assert w.passes == 0 and w.windows and counted.entered == 0
    for r, t in zip(b.reqs, drawn.tolist()):
        assert t != r.origin_input_ids[-1 - (len(r.origin_input_ids) - 1) % 8]           # (else this test would see nothing)
    first = types.SimpleNamespace(reqs=b.reqs, sampling_info=types.SimpleNamespace(penalties=None))
    assert pen.begin_round(first, torch.cat([drawn.reshape(2, 1).long(), torch.zeros((2, 7), dtype=torch.int64)], dim=1)) is not None
    assert counted.counts[:2].sum(1).tolist() == [1, 1] == counted.counts[torch.arange(2), drawn.long()].tolist() and counted.lens[:2].tolist() == [1, 1]


@pytest.mark.parametrize("block", [False, True], ids=["chain", "block"])
@pytest.mark.parametrize("n", [1, 7])
def test_what_does_not_fit_takes_the_pass(n, block):
    wa, wb, ra, rb = _both([n], 8, block)
    assert wb.passes == 1 and not wb.windows and sum(SR.STATS.values()) == 1
    _same(wa, wb, ra, rb)


def test_the_switch_is_read_at_every_pass(monkeypatch):
    for env, passes in (("0", 1), ("99", 1), ("100", 0), ("", 0), ("x", 0)):      # (nothing set = nothing but what was measured says how many rows)
        monkeypatch.setenv(SR.ENV, env)
        _wa, wb, _ra, _rb = _both([100], 8)
        assert wb.passes == passes, env


def test_where_it_pays_is_measured(monkeypatch, caplog):
    """The 95B's times: a short pass 85 ms, a window of four rows 7.5 ms. The first three follow-ups of up to eight of the widest rounds (8 x 4 rows) try the windows, a longer one is the pass's until then; from
    then on each takes the quicker way -- by what the card's clock said."""
    now, late = [0.0], [False]
    caplog.set_level("INFO")

    class Mark:
        def __init__(self, device):
            self.t = now[0]

        def passed(self):
            return not late[0]

        def until(self, end):
            return end.t - self.t

    monkeypatch.setattr(SR, "_Mark", Mark)
    monkeypatch.setattr(SR, "COST", SR._Cost())
    price = {"pass": 85.0, "window": 7.5}

    def ask(rests, rid="r", W=4):
        m, b = _world(rests, W)
        w = Worker(m, W, False)
        for r in b.reqs:
            r.rid = rid
        w.tick = lambda what: now.__setitem__(0, now[0] + price[what])
        SR.forward(w, b, w._target)
        assert (w.passes == 0) == bool(w.windows)
        return "windows" if w.windows else "pass"

    price["pass"] = 4.0                                                          # the start's prompts: no prefix, few rows, nothing beside them -- no follow-up is ever that quick
    assert ask([32], rid="formhp-cxxwarm-smoke-1") == "pass" and ask([64], rid="formhp-cxxwarm-greedy-bs1-0") == "pass" and not SR.COST.ms and not SR.COST.open
    price["pass"] = 85.0
    assert [ask([n]) for n in (257, 33, 200, 5)] == ["pass"] + ["windows"] * 3     # nobody knows yet what a window costs: tried three times (24.12.: a follow-up longer than one round never tried it, and all were)
    assert [ask([n]) for n in (64, 48, 45, 44, 40, 9)] == ["pass", "pass", "pass", "windows", "windows", "windows"]      # 12 windows = 90 ms, 11 = 82.5 ms
    assert SR.STATS["the pass is quicker for so many rows"] == 4
    said = [r.getMessage() for r in caplog.records if "not for this pass: the pass is quicker" in r.getMessage()]      # (24.12.: named once, nobody saw that every follow-up took the pass)
    assert len(said) == 4 and "not known yet in rounds" in said[0] and "rows: 120 ms in rounds, not known yet in a pass (rows=64 behind " in said[1] and \
        "rows: 90 ms in rounds, 85 ms in a pass (rows=48 behind " in said[2] and said[2].endswith("no. 3 for this reason; taken so far 3)"), said
    price["window"] = 5.0
    assert ask([44]) == "windows" and ask([64]) == "windows"                     # 80 ms: rounds became quicker, the smallest of the last nine says so
    price["window"] = 7.5
    assert ask([44, 60]) == "windows"                                            # two at once, 104 rows: a pass of that width was never measured, it costs at least what the small one does
    late[0] = True
    price["window"] = 0.1
    ask([44])
    assert SR.COST.least("window", 1) == 5.0                                     # (a time counts when its end has passed on the card)
    for _ in range(SR.KEEP):
        SR.COST.ms[("window", 1)].append(20.0)
    assert ask([20]) == "pass" and ask([12]) == "windows"                        # what was once quick is forgotten


def test_nobody_waits_longer_than_for_the_pass(monkeypatch):
    """The Qwen's times (start 14 of 23.12.: a pass of 129 .. 256 rows 290 ms, of 513 .. 1 024 rows 320 ms; a round of 64 rows 31 ms, of 8 rows 15 ms): however long the rest is, the way that goes takes no longer
    than the pass of that width does, and nothing but these times decides where the rounds end."""
    monkeypatch.setattr(SR, "RETRY", 1 << 30)
    c = SR._Cost()
    c.ms.update({("pass", 64): [150.0], ("pass", 256): [290.0], ("pass", 1024): [320.0], ("window", 1): [15.0] * 3, ("wide", 1): [31.0] * 3})
    wide = lambda n: [("wide", [(0, 0, 64)])] * -(-n // 64)  # noqa: E731
    goes = [n for n in range(1, 3000) if not c.pass_is_quicker(wide(n), n, 64)]
    assert goes == list(range(1, 641)) and all(c.of(wide(n)) < c.least("pass", SR._step(n)) for n in goes)      # ten rounds = 310 ms
    c.ms[("wide", 1)] = [16.0] * 3
    assert not c.pass_is_quicker(wide(1200), 1200, 64)                           # quicker rounds: further, without a word in the code
    del c.ms[("wide", 1)]
    assert c.of(wide(200)) is None and [c.pass_is_quicker(wide(n), n, 64) for n in (64, 512, 513, 5000)] == [False, False, True, True]


def test_every_kind_of_round_is_measured_before_the_pass_may_win(monkeypatch):
    """pd-v100 on the 95B, 24.12.: a round of 4 rows 7 ms, one of 32 rows 13.8 ms, a pass of 93 rows 125 ms. The first three rests took 29, 42 and 39 rounds of 4; from then on that kind had a price, the
    wide one never got one, and 24 x 7 = 168 ms lost against the pass, 25 follow-ups in a row. With every kind measured the rest takes 3 x 13.8 = 41 ms."""
    monkeypatch.setattr(SR, "COST", SR._Cost())
    monkeypatch.setattr(SR.wide_round, "of", lambda runner: types.SimpleNamespace(W=32, table_rows=lambda: 1 << 20, fits=lambda end: True))
    price = {"window": 7.0, "wide": 13.8, "pass": 125.0}

    def ask(n):
        m, b = _world([n], 4)
        w = Worker(m, 4, False)
        way = SR.ways(w, b)[0]
        if SR.COST.pass_is_quicker(way, n, 32):
            SR.COST.ms[("pass", SR._step(n))].append(price["pass"])
            return "pass"
        for kind in {k for k, _p in way}:
            SR.COST.ms[(kind, 1)].append(price[kind])
        return SR.said(way, 4, types.SimpleNamespace(W=32))
    assert [ask(n) for n in (113, 166, 155)] == ["4 x 32 rows", "6 x 32 rows", "5 x 32 rows"]                      # (not 29, 42 and 39 rounds of 4)
    assert ask(144) == "4 x 4 rows + 4 x 32 rows"                                # the narrow one gets its turn where few of them do
    assert [ask(n) for n in (93, 61)] == ["pass", "pass"] and [ask(n) for n in (93, 61, 113)] == ["3 x 32 rows", "2 x 32 rows", "5 x 4 rows + 3 x 32 rows"]      # what the pass takes is asked once a width, then the clock decides
    assert [ask(20) for _ in range(5)] == ["5 x 4 rows"] + ["1 x 32 rows"] * 4 and ask(113) == "4 x 32 rows"                               # 35 ms against 14
    price["pass"] = 30.0
    seen = [ask(93) for _ in range(SR.RETRY + 2)]
    assert seen[0] == "3 x 32 rows" and seen[-1] == "pass" and SR.COST.least("pass", 128) == 30.0                 # what is not taken is looked at once in RETRY: here the pass became the quicker one ..
    price["wide"] = 4.0
    seen = [ask(93) for _ in range(SR.RETRY + 2)]
    assert seen[0] == "pass" and seen[-1] == "3 x 32 rows"                       # .. and here the rounds


def test_a_round_nobody_knows_is_tried_and_the_first_one_does_not_decide():
    """pd-v100 on the 95B, 24.12.: the first round of a start meets cold experts. Its time alone would send every later rest through the pass, and nobody would ever ask again."""
    c, wide = SR._Cost(), lambda n: [("wide", [(0, 0, 32)])] * -(-n // 32)
    c.ms[("pass", 256)] = [170.0]
    for cold in (400.0, 60.0):
        c.ms[("wide", 1)].append(cold)
        assert not c.pass_is_quicker(wide(205), 205, 32) and c.pass_is_quicker(wide(257), 257, 32)
    c.ms[("wide", 1)].append(22.0)
    assert not c.pass_is_quicker(wide(205), 205, 32) and c.pass_is_quicker(wide(250), 250, 32)       # 7 x 22 = 154 ms, 8 x 22 = 176 ms: from here on the clock decides
    d = SR._Cost()
    d.ms[("wide", 1)].extend([22.0] * 3)
    assert not d.pass_is_quicker(wide(32), 32, 32) and d.pass_is_quicker(wide(33), 33, 32)           # what the PASS takes is not known: it is asked where one round does not do


@pytest.mark.parametrize("block", [False, True], ids=["chain", "block"])
@pytest.mark.parametrize("n, at", [(100, 64), (100, 100), (224, 192), (31, 1), (70, 6), (70, 7)])
def test_the_state_the_tree_keeps_of_a_row_inside(n, at, block):
    """The tree keeps the state at the last multiple of 64 rows of the pass, not at its end."""
    out = []
    for go in (lambda w, b: w._target(b), lambda w, b: SR.forward(w, b, w._target)):
        m, b = _world([n], 8, keep=(0,))
        b.reqs[0].mamba_last_track_seqlen = b.prefix_lens[0] + at
        w = Worker(m, 8, block)
        out.append((w, go(w, b)))
    (wa, ra), (wb, rb) = out
    assert wb.passes == 0
    _same(wa, wb, ra, rb)
    m, b = _world([n], 8)
    s = m.p.state[SLOTS].clone()
    for k in range(at):
        s, _h = m.row(0, b.prefix_lens[0] + k, int(b.input_ids[k]), s)
    assert torch.allclose(wb.m.p.state[TRACKS], s, atol=1e-12)


def test_the_running_server_can_switch_it():
    from flliper.srt import formhp_cxxwarm, formhp_kvint8, formhp_pf2b_switches
    from flliper.srt.constants import HEALTH_CHECK_RID_PREFIX

    assert {SR.ENV, SR.CHECK_ENV, SR.WAY_ENV, CK.LIMIT_ENV} <= set(formhp_pf2b_switches.NAMES)
    assert all(r.startswith(SR.START_RIDS) for r in (formhp_cxxwarm.RID_PREFIX, formhp_kvint8.WARMUP_RID_PREFIX, HEALTH_CHECK_RID_PREFIX))


def test_a_pending_self_test_of_the_rounds_waits_outside(monkeypatch):
    m, b = _world([25], 8)
    w = Worker(m, 8, True)
    monkeypatch.setitem(DF._PENDING, id(w.graphs), "a check")
    SR.forward(w, b, w._target)                                                             # (Graphs.load_batch: none in sight)
    assert DF.active_for(w.graphs) == "a check"


def _pic(*offsets):
    return types.SimpleNamespace(mm_items=[types.SimpleNamespace(offsets=list(offsets))])


# -- the comparison is an instrument: with the server's own forward batch and output object, and with everything that can go wrong in it ---------------------------------------------------------------
class RealOut(Worker):
    """The two models' output objects as their servers make them: ForwardBatch.init_new (it TAKES the wish for hidden rows from the batch it is given) and LogitsProcessor.forward, built by its constructor -- the
    chain's with the final hidden rows (the 95B), the block's with the drafter's layers side by side (the Qwen)."""

    def __init__(self, model, W, block, monkeypatch):
        super().__init__(model, W, block)
        from flliper.srt.layers import logits_processor as LP

        r = self.target_worker.model_runner
        r.device, r.model_is_mrope, r.use_ngram_embedding = self.device, False, False
        r.server_args = types.SimpleNamespace(enable_lora=False, enable_lora_overlap_loading=False, attention_backend="flashinfer", rl_on_policy_target=None)
        r.sample = lambda lo, fb: lo.next_token_logits.argmax(-1).to(torch.int32)
        monkeypatch.setattr(FB.ForwardBatch, "init_new", INIT_NEW)
        monkeypatch.setattr(FB, "get_server_args", lambda: r.server_args)
        monkeypatch.setattr(FB, "enable_num_token_non_padded", lambda: False)      # (one process: no expert group to ask)
        monkeypatch.setattr(FB, "compute_position", lambda backend, prefix, lens, total: FB.compute_position_torch(prefix, lens))
        for k, v in (("get_server_args", lambda: types.SimpleNamespace(enable_dp_lm_head=False, enable_fp32_lm_head=False, enable_mis=False, rl_on_policy_target=None, speculative_algorithm="x",
                                                                       speculative_cross_algorithm=False)),
                     ("get_parallel", lambda: types.SimpleNamespace(tp_size=1, attn_dp_size=1, attn_tp_size=1)), ("tp_vocab_ratios", lambda *a: None)):
            monkeypatch.setattr(LP, k, v)
        monkeypatch.setattr(LP.triton_symm_mem_ag, "recommended_max_tokens", lambda **k: 128)
        monkeypatch.setattr(LP.triton_symm_mem_ag, "MultimemAllGatherer", lambda **k: None)
        self.lp, self.head = LP.LogitsProcessor(types.SimpleNamespace(vocab_size=V)), torch.nn.Linear(H, V, bias=False)
        self.head.weight.data = model.out.T.float()
        self.block, r.model = block, types.SimpleNamespace(logits_processor=self.lp, lm_head=self.head)

    def _cow(self, fb):
        for src, dst in _copies(self.batch):
            self.m.p.state[dst] = self.m.p.state[src]

    def _out(self, ids, hid, fb):
        hid = hid.float()
        return types.SimpleNamespace(logits_output=self.lp(ids, hid, self.head, fb, aux_hidden_states=[hid, 2 * hid] if self.block else None), can_run_cuda_graph=True)

    def _target(self, batch=None, forward_batch=None, is_verify=False, skip_attn_backend_init=False):
        if is_verify:
            win = self.graphs.win
            self.windows.append(win)
            hid, _logits = self.m.window(win)
            return self._out(win.input_ids, hid, forward_batch)
        self.passes += 1
        fb = FB.ForwardBatch.init_new(batch, self.target_worker.model_runner)
        hid, _logits = self.m.prompt_pass(batch)
        res = self._out(batch.input_ids, hid, fb)
        res.next_token_ids = res.logits_output.next_token_logits.argmax(-1).to(torch.int32)
        return res


def _real(rests, block, monkeypatch, check="3", **kw):
    from flliper.srt.speculative.spec_info import SpeculativeAlgorithm

    rests = [rests] if isinstance(rests, int) else rests
    m, b = _world(rests, 8, **kw)
    w = RealOut(m, 8, block, monkeypatch)
    w.batch, b.spec_algorithm, b.capture_hidden_mode = copy.copy(b), SpeculativeAlgorithm.NONE, FB.CaptureHiddenMode.FULL
    b.multimodal_inputs, b.extend_num_tokens = [None] * len(rests), sum(rests)
    real = w.graphs.load_batch

    def load(fb):
        real(fb)

    def can_run(fb):
        return True

    w.graphs.can_run_graph, w.graphs.load_batch = can_run, load
    keep = SR._window_batch
    monkeypatch.setattr(SR, "_window_batch", lambda *a: w.graphs.__dict__.setdefault("wins", []).append(keep(*a)) or setattr(w.graphs, "win", w.graphs.wins[-1]) or w.graphs.win)
    monkeypatch.setenv(SR.CHECK_ENV, check)
    return w, b


def _lines(caplog, *what):
    return [r.getMessage() for r in caplog.records if all(x in r.getMessage() for x in what)]


@pytest.mark.parametrize("rests, keep", [([25], ()), ([64], (0,)), ([64, 30], (0,)), ([9], ())])
@pytest.mark.parametrize("block", [False, True], ids=["95B", "qwen"])
def test_the_check_reads_every_way_and_the_pass_answers(rests, keep, block, monkeypatch, caplog):
    """The rounds, the pass in two pieces, the pass once more, the pass: each from the start state, every row compared; what stands afterwards is one pass's."""
    w, b = _real(rests, block, monkeypatch, keep=keep)
    with caplog.at_level("INFO"):
        res = SR.forward(w, b, w._target)
    n, two = sum(rests), len(rests) == 1 and rests[0] >= 16
    ways = ["rounds", "pieces", "again"] if two else ["rounds", "again"]
    assert [x.split(" CHECK ")[1].split(" ")[0] for x in _lines(caplog, " CHECK ", " rows=")] == ways and not _lines(caplog, "CHECK OFF")
    for name in ways:
        (x,) = _lines(caplog, f" CHECK {name} rows={','.join(map(str, rests))} behind ")
        off = [float(v) for v in re.findall(r"(\S+) \(part", x)]
        assert f"another first choice in 0 of {n} rows" in x and "hidden rows not given" not in x and len(off) >= 3 and max(off) < 1e-9, x
        assert ("kept states not given" in x) == (not keep or name == "pieces")
    (x,) = _lines(caplog, "CHECK VERDICT")
    assert f"this reading ({n} rows): 1.00 times as many other first choices, log probs 1.00 times" in x and SR._RUN["off"] is None
    assert w.passes == (4 if two else 2) and res.logits_output.hidden_states.shape == (n, H * (1 + block))      # the pass's own rows: of 23.12. they were None
    m, b0 = _world(rests, 8, keep=keep)
    hid, _l = m.prompt_pass(b0)
    assert torch.allclose(res.logits_output.hidden_states[:, :H], hid.float()) and torch.allclose(m.p.state, w.m.p.state, atol=1e-9) and torch.allclose(m.p.kv, w.m.p.kv, atol=1e-9)


@pytest.mark.parametrize("block", [False, True], ids=["95B", "qwen"])
def test_a_check_with_the_way_itself_off(block, monkeypatch, caplog):
    """Until the comparison is clear nobody is answered this way. As many as asked for are compared, the pass answers all of them; whatever they cost, however long they are."""
    monkeypatch.setenv(SR.ENV, "0")
    monkeypatch.setattr(SR.COST, "pass_is_quicker", lambda way, rows, fits: True)
    w, b = _real(25, block, monkeypatch, check="1")
    with caplog.at_level("INFO"):
        SR.forward(w, b, w._target)
        assert len(_lines(caplog, "CHECK VERDICT")) == 1 and w.passes == 4 and len(w.windows) == 4
        assert SR.refusal(w, b) == "switched off"
        SR.forward(w, b, w._target)
    assert w.passes == 5 and len(w.windows) == 4 and len(_lines(caplog, "CHECK VERDICT")) == 1


@pytest.mark.parametrize("block", [False, True], ids=["95B", "qwen"])
@pytest.mark.parametrize("wrong", ["no cells", "the windows fail half way", "the look into the rounds fails", "no hidden rows at all", "the pass's result is another object", "the states cannot be read", "the head says something else"])
def test_an_error_of_the_check_never_ends_the_server(wrong, block, monkeypatch, caplog):
    w, b = _real(25, block, monkeypatch)
    whole = w._target
    if wrong == "no cells":
        b.out_cache_loc = None
    elif wrong == "the windows fail half way":
        real, n = w.m.window, []
        monkeypatch.setattr(w.m, "window", lambda win: n.append(1) or (real(win) if len(n) < 3 else 1 / 0))
    elif wrong == "the look into the rounds fails":
        monkeypatch.setattr(SR._Block if block else SR._Chain, "full_vocab", lambda self, logits: logits if len(logits) == 1 else 1 / 0)      # (the last row's own call goes well)
    elif wrong == "no hidden rows at all":
        b.capture_hidden_mode = FB.CaptureHiddenMode.NULL
    elif wrong == "the pass's result is another object":
        whole = lambda batch: types.SimpleNamespace(kept=w._target(batch))  # noqa: E731
    elif wrong == "the head says something else":
        monkeypatch.setattr(CK, "rows_of", lambda rows, at, model, seen, res, real=CK.rows_of: real(rows, at, types.SimpleNamespace(logits_processor=types.SimpleNamespace(_get_logits=lambda h, *x: -5 * w.lp._get_logits(h, *x))), seen, res))
    else:
        monkeypatch.setattr(SR, "_states", lambda mp, slots: 1 / 0)
    with caplog.at_level("INFO"):
        res = SR.forward(w, b, whole)
    res = getattr(res, "kept", res)
    m, b0 = _world([25], 8)
    _hid, logits = m.prompt_pass(b0)
    assert torch.allclose(res.logits_output.next_token_logits, logits.float(), atol=1e-5)
    assert torch.allclose(m.p.state, w.m.p.state, atol=1e-9) and torch.allclose(m.p.kv, w.m.p.kv, atol=1e-9)      # the pass began from the start state and its values stand
    said, off = _lines(caplog, "CHECK OFF"), _lines(caplog, " OFF until the next start: ")
    assert len(off) == (wrong == "the windows fail half way"), off                # (an error of the rounds is theirs, whoever asked for them)
    SR._RUN["off"] = None
    if wrong == "no hidden rows at all":
        assert not said and len(_lines(caplog, "hidden rows not given")) == 3
        return
    assert len(said) == 1 and SR.STATS["check failed"] == 1 and SR._CHECKED["left"] == 0 and not _lines(caplog, "VERDICT")
    monkeypatch.undo()                                                           # the next ones are read as if nobody had asked


@pytest.mark.parametrize("why, change", [
    ("a picture in the rest", lambda b: setattr(b.reqs[0], "multimodal_inputs", _pic((3, 40), (120, 140)))),
    ("a piece of a longer prompt", lambda b: b.reqs[0].origin_input_ids.extend([1, 2, 3])),
    ("no prefix", lambda b: (b.prefix_lens.__setitem__(0, 0), setattr(b.reqs[0], "origin_input_ids", b.reqs[0].origin_input_ids[130:]))),
    ("values of prompt rows are asked for", lambda b: setattr(b, "return_logprob", True)),
    ("the prefix is still being loaded", lambda b: setattr(b, "hicache_consumer_index", 2)),
    ("a state has to be kept that is not in the rest", lambda b: (setattr(b, "mamba_track_mask_cpu", [True]), setattr(b.reqs[0], "mamba_last_track_seqlen", 130))),
    ("a state has to be kept that is not in the rest", lambda b: (setattr(b, "mamba_track_mask_cpu", [True]), setattr(b.reqs[0], "mamba_last_track_seqlen", 156))),
    ("a state has to be kept that is not in the rest", lambda b: (setattr(b, "mamba_track_mask_cpu", [True]), setattr(b.reqs[0], "mamba_last_track_seqlen", None))),
    ("a state has to be kept that is not in the rest", lambda b: (setattr(b, "mamba_track_mask_cpu", None), setattr(b, "mamba_track_mask", torch.tensor([False])))),
    ("rows without tokens", lambda b: setattr(b, "input_embeds", torch.zeros(1))),
    ("a session or an adapter of its own way", lambda b: setattr(b.reqs[0], "lora_id", "x")),
    ("no prompt pass", lambda b: setattr(b, "forward_mode", FB.ForwardMode.DECODE)),
    ("a prompt of the start itself", lambda b: setattr(b.reqs[0], "rid", "formhp-cxxwarm-smoke-1")),
    ("a prompt of the start itself", lambda b: setattr(b.reqs[0], "rid", "HEALTH_CHECK_1")),
])
def test_every_reason_is_named(why, change):
    m, b = _world([25], 8)
    change(b)
    assert SR.refusal(Worker(m, 8, False), b) == why


def test_the_worker_and_the_server_have_to_fit(monkeypatch):
    m, b = _world([25], 8)
    for block, change, why in ((False, lambda w: setattr(w, "topk", 2), "no chain of drafts"), (False, lambda w: setattr(w, "plan_stream", object()), "the plan of a round has a stream of its own"),
                               (True, lambda w: setattr(w, "_solo_is_shadow", True), "a rank that only mirrors the draft"), (True, lambda w: setattr(w, "_cross_dual_capture", True), "two drafts are fed at once"),
                               (True, lambda w: setattr(w.graphs, "capture_bs", [2, 4]), "no recorded round of this size"), (False, lambda w: setattr(w.graphs, "num_tokens_per_bs", 4), "no recorded round of this size")):
        w = Worker(m, 8, block)
        assert SR.refusal(w, b) is None
        change(w)
        assert SR.refusal(w, b) == why
    monkeypatch.setattr(formhp_detach, "_HOST_DETACHED", False)
    assert SR.refusal(Worker(m, 8, True), b) == "not the Form B host alone"


def test_a_picture_in_the_cached_prefix_is_no_reason():
    m, b = _world([25], 8)
    b.reqs[0].multimodal_inputs = _pic((3, 40), (60, 129))
    assert SR.refusal(Worker(m, 8, False), b) is None


def test_positions_behind_a_picture_are_the_pass_s(monkeypatch):
    """The real position code of both kinds of forward: 10 rows of text, a picture of 6 x 8 places (its 48 rows span 8 positions), text. The rest lies behind it."""
    from flliper.srt.managers.schedule_batch import MultimodalInputs

    n, pic = 155, torch.stack([torch.full((48,), 10), 10 + torch.arange(48) // 8, 10 + torch.arange(48) % 8])
    behind = 18 + torch.arange(n - 58)
    pos = torch.cat([torch.arange(10).expand(3, -1), pic, behind.expand(3, -1)], 1)
    mm = MultimodalInputs(mm_items=[], mrope_positions=pos, mrope_position_delta=torch.tensor([[int(pos.max()) + 1 - n]]))
    m, b = _world([25, 63], 8)                                                   # (the second one begins four windows earlier: alone, without a picture)
    b.multimodal_inputs, b.req_pool_indices_cpu = [mm, None], b.req_pool_indices.clone()
    monkeypatch.setattr(FB, "get_server_args", lambda: types.SimpleNamespace(rl_on_policy_target=None))
    runner = types.SimpleNamespace(device=torch.device("cpu"), model_is_mrope=True)

    def fb(mode, at):
        f = object.__new__(FB.ForwardBatch)
        f.__dict__.update(forward_mode=mode, seq_lens=torch.tensor(at), seq_lens_cpu=torch.tensor(at), mrope_positions=None)
        return f

    whole = fb(FB.ForwardMode.EXTEND, [155, 140])
    whole._compute_mrope_positions(runner, b)
    assert whole.mrope_positions.shape == (3, 88) and whole.mrope_positions[:, 0].tolist() == [90, 90, 90]
    for part in SR.windows([25, 63], 8):
        who, at = [i for i, _d, _v in part], [b.prefix_lens[i] + d for i, d, _v in part]
        w = SR._window_batch(b, who, at, torch.device("cpu"))
        assert w.multimodal_inputs == [[mm, None][i] for i in who] and w.req_pool_indices_cpu.tolist() == w.req_pool_indices.tolist() == who
        w.spec_info = types.SimpleNamespace(positions=torch.tensor([a + k for a in at for k in range(8)]))
        f = fb(FB.ForwardMode.TARGET_VERIFY, at)
        f.compute_spec_mrope_positions(runner, w)
        at_pass = [[0, 25][i] + d + k for i, d, _v in part for k in range(8)]
        assert torch.equal(f.mrope_positions, whole.mrope_positions[:, at_pass])


def test_the_check_reads_packed_cells_as_numbers():
    from flliper.srt import formhp_kvint8 as KI

    x = torch.randn(40, 2, 256)
    for align in (1, 16):
        geo = KI.geometry(2, 256, align)
        packed = KI.quantize_rows(x, align=align)
        kv = types.SimpleNamespace(get_cpu_copy=lambda c, p=packed: ([[[p[c], p[c]]]], None), full_kv_pool=types.SimpleNamespace(kv_int8_geometry=geo), qsa_compress_ratio=4,
                                   qsa_compressed_k_buffer_pool=[torch.arange(10.0)[:, None, None]])
        rows, keys = SR._cells(kv, torch.arange(8, 27))
        assert len(rows) == 2 and SR._rel(rows, [x[8:27]] * 2)[0] < 1e-2 and keys[0].view(-1).tolist() == [2.0, 3.0, 4.0, 5.0]      # (group 6 is not whole yet)


@pytest.mark.parametrize("n, rid, passes", [(25, "r0", 0), (300, "r0", 0), (25, "formhp-cxxwarm-smoke-1", 1)])
@pytest.mark.parametrize("block", [False, True], ids=["chain", "block"])
def test_the_workers_own_prompt_step(block, n, rid, passes):
    """The whole forward_batch_generation of both workers for a prompt pass -- a follow-up, a longer prompt, a prompt of the start -- up to the draft's side of it."""
    a, ba = _world([n], 8)
    b, bb = _world([n], 8)
    wa, wb, said = Worker(a, 8, block), Worker(b, 8, block), []
    bb.reqs[0].rid = rid
    if block:
        cls = DW.DFlashWorkerV2
        wb.__dict__.update(_solo_pool_mapper=None, _window_pool=False, _cross_dual_capture=False, draft_window_size=2048, _validate_phase1_sampling_support=lambda batch: None, prefill_after_target=lambda batch, out: ("draft", out.logits_output.hidden_states))
        for name in ("_bump_fwd_seq", "_extend_note_and_capture", "forward_extend_target", "forward_extend_finish"):
            setattr(wb, name, types.MethodType(getattr(cls, name), wb))
    else:
        cls = EW.EAGLEWorkerV2
        wb.__dict__.update(speculative_algorithm=types.SimpleNamespace(is_standalone=lambda: False), _spec_solo_active=False)
        wb.draft_worker.__dict__.update(draft_tp_context=lambda g: contextlib.nullcontext(), draft_runner=types.SimpleNamespace(tp_group=None),
                                        _draft_extend_for_prefill=lambda batch, hidden, ids, mm: ("draft", hidden))
        wb._extend_draft_phase = types.MethodType(cls._extend_draft_phase, wb)
    ra, rb = wa._target(ba), cls.forward_batch_generation(wb, bb, on_publish=said.append)
    assert wb.passes == passes and len(wb.windows) == (0 if passes else -(-n // 8)) and bb.capture_hidden_mode == FB.CaptureHiddenMode.FULL
    assert said[0].tolist() == bb.seq_lens.tolist() == rb.new_seq_lens.tolist() and rb.next_draft_input[0] == "draft"
    assert torch.allclose(rb.next_draft_input[1], ra.logits_output.hidden_states, atol=1e-12)      # what the draft reads the prompt from
    _same(wa, wb, ra, rb)


@pytest.mark.parametrize("name", ["the state of the last row of the window", "the narrow window last", "no copy of the prefix's state", "nothing kept for the tree"])
def test_mutants_are_not_the_prompt_pass(name, monkeypatch):
    if name.startswith("the state"):
        real = SR._commit
        monkeypatch.setattr(SR, "_commit", lambda w, win, part, *a: real(w, win, [(i, d, 8) for i, d, _v in part], *a))
    elif name.startswith("the narrow"):
        monkeypatch.setattr(SR, "windows", lambda lens, W: [[(0, k, min(W, lens[0] - k))] for k in range(0, lens[0] - W + 1, W)] + [[(0, lens[0] - W, W)]])
    elif name.startswith("no copy"):
        monkeypatch.setattr(Worker, "_cow", lambda self, fb: None)
    else:
        real = SR._commit
        monkeypatch.setattr(SR, "_commit", lambda w, win, part, kept, W: real(w, win, part, [[] for _ in kept], W))
    wa, wb, ra, rb = _both([25], 8, keep=(0,))
    with pytest.raises(AssertionError):
        _same(wa, wb, ra, rb)


def test_the_rotary_table_reaches_behind_the_widest_round(monkeypatch):
    """The rows of a round that lie behind the prompt's end are computed too. Asked once a read, with the pass's own batch (c27: a stand-in without ``forward_mode`` went to the real function, 24.12.)."""
    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lazy

    asked = []
    monkeypatch.setattr(lazy, "any_installed", lambda: True)
    monkeypatch.setattr(lazy, "ensure_capacity_for_position", lambda needed, extra=0: asked.append((needed, extra)))
    m, b = _world([25, 9], 8)
    w = Worker(m, 8, False)
    before = b.seq_lens_cpu.tolist()
    SR.forward(w, b, w._target)
    assert w.passes == 0 and asked == [(130 + 25 + 8 + 3 * 4 * 2 + 64, 0)] and b.seq_lens_cpu.tolist() == before


@pytest.mark.parametrize("block", [False, True], ids=["chain", "block"])
@pytest.mark.parametrize("at", ["refusal", "the pass's batch", "launch 1", "launch 2", "commit 2", "sample"])
def test_an_error_leaves_the_prompt_to_the_pass(monkeypatch, caplog, block, at):
    """Wherever this way breaks, the prompt is answered by the pass from the state behind its prefix, named once; until the next start every prompt goes there."""
    rests = [25]
    a, ba = _world(rests, 8)
    want = Worker(a, 8, block)
    res_a = want._target(ba)
    m, b = _world(rests, 8)
    w, n = Worker(m, 8, block), collections.Counter()

    def breaks(real, name, when):
        def f(*x, **k):
            n[name] += 1
            if n[name] == when:
                raise AttributeError("no attribute 'x'")
            return real(*x, **k)
        return f

    if at == "refusal":
        monkeypatch.setattr(SR, "ways", breaks(SR.ways, at, 1))
    elif at == "the pass's batch":
        w.target_worker.model_runner._ensure_rope_cache_for_batch = breaks(None, at, 1)
    elif at == "sample":
        w.target_worker.model_runner.sample = breaks(w.target_worker.model_runner.sample, at, 1)
    elif at == "commit 2":
        monkeypatch.setattr(SR, "_commit", breaks(SR._commit, at, 2))
    else:
        w._round = breaks(w._round, at, int(at[-1]))
    fields = dict(vars(b))
    with caplog.at_level("INFO"):
        res = SR.forward(w, b, w._cow_and_target)
        assert w.passes == 1 and res.by == "the pass" and torch.equal(res.logits_output.next_token_logits, res_a.logits_output.next_token_logits) and torch.equal(m.p.state[0], a.p.state[0])
        assert all(vars(b)[k] is v for k, v in fields.items())
        m2, b2 = _world([25], 8, seed=2)
        w2 = Worker(m2, 8, block)
        assert SR.forward(w2, b2, w2._target).by == "the pass" and w2.windows == []
    said = [r.getMessage() for r in caplog.records if "OFF until the next start" in r.getMessage()]
    assert len(said) == 1 and "no attribute 'x'" in said[0] and ("behind its first round" in said[0]) == (at in ("launch 1", "launch 2", "commit 2", "sample"))
    SR._RUN["off"] = None


def test_a_prompt_that_goes_on_from_its_own_slot_takes_the_pass():
    """The last piece of a longer prompt: the rounds would move the one state it has, and after an error nobody could answer it any more."""
    m, b = _world([25], 8)
    b.mamba_cow_src_indices = b.mamba_cow_dst_indices = None
    w = Worker(m, 8, False)
    assert SR.refusal(w, b) == "its start state is nowhere else" and SR.forward(w, b, w._target).by == "the pass" and w.windows == []


def test_an_error_without_a_way_back_ends_that_request_alone(monkeypatch, caplog):
    """Should such a prompt be read in rounds all the same: the server goes on, the request ends with the error and nothing of it goes into the prefix tree."""
    from flliper.srt.managers.schedule_batch import FINISH_ABORT

    m, b = _world([25], 8)
    w, real, calls, asked = Worker(m, 8, False), SR._commit, [], []

    def commit(*x):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("the second commit")
        real(*x)

    monkeypatch.setattr(SR, "_commit", commit)
    monkeypatch.setattr(SR, "_from_the_start", lambda *x: asked.append(1) or len(asked) == 1)      # (let in, then gone)
    with caplog.at_level("INFO"):
        res = SR.forward(w, b, w._cow_and_target)
    (r,) = b.reqs
    assert res.by == "the pass" and w.passes == 1 and r.skip_radix_cache_insert is True and isinstance(r.to_finish, FINISH_ABORT)
    said = r.to_finish.to_json()
    assert said["type"] == "abort" and "the second commit" in said["message"] and int(said["status_code"]) == 500
    r.output_ids.append(int(res.next_token_ids[0]))
    r.update_finish_state()
    assert r.finished() and r.finished_reason.to_json()["message"] == said["message"]
    assert [x for x in caplog.records if "the request ends with this error" in x.getMessage()]
    SR._RUN["off"] = None
