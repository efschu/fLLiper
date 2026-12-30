# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 FORMHP-WIDE-ROUND: the short rest of a prompt in ONE recorded round of one request and as many rows as the widest round has -- the same first token, hidden rows, K/V, keys and states as the
prompt pass, for 1 .. 65 rows, beside running sessions.

THE POOLS are the server's own, built by their constructors: MambaPool in both forms (a state a step: the 95B; the ring of records: the Qwen), the per-layer embeddings' ShortConvPool and NGramPool, the sparse
attention's QSATokenToKVPool. THE MODEL is a small one that uses every one of them the way the real layers do: a row advances the recurrent state, the conv window, the token history and the side state, writes its
K/V into the cell the table names, stores its key into the pending ring, pools a group of four when it closes, and reads all of it. What only the card can say -- the recording itself -- is the comparison of both
ways in the running server (FLLIPER_FORMHP_SHORT_READ_CHECK)."""
import contextlib
import dataclasses
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_short_read_1223 as T  # noqa: E402
from flliper.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateDType, Mamba2StateShape  # noqa: E402
from flliper.srt.managers.schedule_batch import Req, ScheduleBatch  # noqa: E402
from flliper.srt.mem_cache import qsa_kv_pool as QK  # noqa: E402
from flliper.srt.mem_cache.memory_pool import MambaPool  # noqa: E402
from flliper.srt.mem_cache.ple_state_pool import NGramPool, ShortConvPool  # noqa: E402
from flliper.srt.model_executor import forward_batch_info as FB  # noqa: E402
from flliper.srt.pdflip.turn_anchor import TurnTracks, insert_verdict  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.srt.speculative import formhp_short_read as SR  # noqa: E402
from flliper.srt.speculative import formhp_verify_rowmask as RM  # noqa: E402
from flliper.srt.speculative import formhp_wide_round as WR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
_env = T._env
V, H, ROWS, CELLS, LONG, SNAP, KEEP, F64 = 97, 16, 9, 4096, 600, 20, 30, torch.float64


def _mamba(ring, steps):
    shape = Mamba2StateShape(conv=[(H, 3)], temporal=(1, 4, 4), intermediate_size=H, conv_dim=H, ssm_state_size=4, num_heads=1, head_dim=4, state_size=4, conv_kernel=4, num_k_heads_per_tp=1)
    return MambaPool(size=40, spec_state_size=ROWS - 1, cache_params=Mamba2CacheParams(shape=shape, layers=[0], dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=torch.bfloat16)), mamba_layer_ids=[0],
                     device="cpu", speculative_num_draft_tokens=steps, speculative_eagle_topk=1, linear_replayssm_cache_len=16, enable_linear_replayssm_spec=ring)


class Pool:
    """HybridReqToTokenPool's side of it, and the K/V."""

    def __init__(self, monkeypatch, ring, steps):
        self.req_to_token = torch.zeros((ROWS, LONG), dtype=torch.int64)
        self.kv = torch.full((CELLS, H), 7.0, dtype=F64)
        self.pooled = torch.full((CELLS // 4, H), 5.0, dtype=F64)
        self.mamba_pool = _mamba(ring, steps)
        c = self.mamba_pool.mamba_cache
        for t in (c.temporal, *c.conv):
            t.fill_(-3)
        self.short_conv_pool = ShortConvPool(size=40, state_shape=(4, 4), layer_ids=[0], dtype=torch.bfloat16, device="cpu", spec_state_size=ROWS - 1, speculative_num_draft_tokens=steps)
        self.ngram_pool = NGramPool(size=40, context_len=2, eos_token_id=0, device="cpu", spec_state_size=ROWS - 1, speculative_num_draft_tokens=steps)
        with monkeypatch.context() as mp:
            mp.setattr(QK.HybridLinearKVPool, "__init__", lambda self, **kw: None)
            mp.setattr(QK.QSATokenToKVPool, "get_kv_size_bytes", lambda self: (0, 0))
            self.kvp = QK.QSATokenToKVPool(size=CELLS, dtype=torch.bfloat16, page_size=64, head_num=1, head_dim=8, full_attention_layer_ids=[3], device="cpu", mamba_pool=None, qsa_index_kv_heads=1,
                                           qsa_index_head_dim=H, qsa_compress_ratio=4, qsa_token_topk=16, num_request_slots=ROWS, qsa_index_on_rank=False, qsa_ring_depth=12)
        self.kvp.get_cpu_copy = lambda cells: [self.kv[cells].clone()]

    def get_mamba_indices(self, rows):
        return rows

    def translate_mamba_indices(self, slots):
        return slots

    def get(self, slot):
        c = self.mamba_pool.mamba_cache
        return [x.to(F64).clone() for x in (c.temporal[0, slot].reshape(-1), c.conv[0][0, slot], self.short_conv_pool.conv_state[0, slot].reshape(-1), self.ngram_pool.context[slot])]

    def set(self, slot, st):
        c = self.mamba_pool.mamba_cache
        c.temporal[0, slot], c.conv[0][0, slot], self.short_conv_pool.conv_state[0, slot], self.ngram_pool.context[slot] = st[0].view(1, 4, 4), st[1], st[2].view(4, 4), st[3].long()


class Model:
    def __init__(self, pool, W, seed=1):
        g = torch.Generator().manual_seed(seed)
        self.p, self.W = pool, W
        self.emb, self.word, self.rec, self.key, self.out = (torch.randn(s, dtype=F64, generator=g) for s in ((V, H), (V, H), (H, H), (H, H), (H, V)))
        self.asked = []

    @staticmethod
    def keep(x):
        return x.to(torch.bfloat16).to(F64)                                      # (what a state slot or a record can hold)

    def row(self, st, slot, pos, tok):
        """One row, as a round and a pass both compute it: every pool as it stands now. -> (states behind it, hidden)"""
        p, kvp, x = self.p, self.p.kvp, self.emb[tok]
        S, conv, side, words = st
        st = [self.keep(torch.tanh(S @ self.rec * 0.4 + x)), self.keep(torch.cat([conv[:, 1:], x[:, None]], 1)), self.keep(0.5 * side + 0.3 * x), torch.tensor([float(words[1]), float(tok)], dtype=F64)]
        cell = int(p.req_to_token[slot, pos])
        p.kv[cell] = torch.tanh(x + 0.01 * pos)
        depth, keys, rope = kvp.qsa_ring_depth, kvp.qsa_key_state_buffer_pool[0], kvp.qsa_rope_position_buffer
        ring = lambda q: slot * depth + q % depth  # noqa: E731
        keys[ring(pos), 0], rope[ring(pos)] = self.keep(torch.tanh(0.5 * x - 0.02 * pos)).to(keys.dtype), pos
        mine = range(pos // 4 * 4, pos + 1)
        assert [int(rope[ring(q), 0]) for q in mine] == list(mine), "a key of the open group is another position's"
        group = torch.stack([keys[ring(q), 0].to(F64) for q in mine])
        if pos % 4 == 3:
            p.pooled[cell // 4] = group.mean(0)
        whole = (pos + 1) // 4
        past, old = p.kv[p.req_to_token[slot, :pos + 1]], p.pooled[p.req_to_token[slot, 3:4 * whole:4] // 4]
        h = st[0] + torch.softmax(past @ self.key @ st[0], 0) @ past + 0.2 * st[1].sum(1) + 0.3 * st[2] + 0.1 * self.word[int(st[3][0])] + (0.4 * old.mean(0) if whole else 0)
        return st, h + (0.7 * group.sum(0) if pos % 4 != 3 else 0)

    def prompt_pass(self, batch):
        hid, logits, at = [], [], 0
        for src, dst in batch.cow:
            self.p.set(dst, self.p.get(src))
        for i, (r, pre, n) in enumerate(zip(batch.reqs, batch.prefix_lens, batch.extend_lens)):
            st = self.p.get(r.req_pool_idx)
            tt = batch.pdflip_turn_tracks
            keep = [(r.mamba_last_track_seqlen, int(batch.mamba_track_indices[i]))] if batch.mamba_track_mask_cpu[i] else []
            keep += [(t, int(s)) for q, t, s in zip(tt.rows, tt.targets, tt.slots) if q == i] if tt is not None else []
            for k in range(n):
                st, h = self.row(st, r.req_pool_idx, pre + k, int(batch.input_ids[at + k]))
                hid.append(h)
                for t, slot in keep:
                    if t == pre + k + 1:
                        self.p.set(slot, st)
            self.p.set(r.req_pool_idx, st)
            logits.append(hid[-1] @ self.out)
            at += n
        return torch.stack(hid), torch.stack(logits)

    def window(self, win):
        """A recorded round of whatever shape stands: it finds its records where the pools say, as a graph recorded in that shape does."""
        tok, b = win.spec_info.draft_token.reshape(-1).tolist(), len(win.reqs)
        W, c, p = len(tok) // b, self.p.mamba_pool.mamba_cache, self.p
        phys, hid = self.p.mamba_pool._intermediate_conv_window_phys[0], torch.zeros((len(tok), H), dtype=F64)
        self.slots, self.asked = win.req_pool_indices.tolist(), RM.window_masks()[0][:len(tok)].tolist() if RM.window_masks() else None
        self.back.linear_attn_backend.forward_metadata = Metadata(win.req_pool_indices.to(torch.int32))      # (a state slot is the request's row here)
        for n, (slot, pos) in enumerate(zip(self.slots, win.seq_lens.tolist())):
            st = p.get(slot)
            at = None if (at := getattr(p.mamba_pool, "verify_places", None)) is None else at.table.tolist()
            if at is None:
                phys[0, n, :, :2] = st[1][:, 1:]
            for k in range(W):
                st, hid[n * W + k] = self.row(st, slot, pos + k, tok[n * W + k])
                if at is None:
                    phys[0, n, :, 2 + k] = st[1][:, 2]
                p.short_conv_pool.intermediate_conv_state[0, n, k] = st[2].view(4, 4)
                p.ngram_pool.intermediate_context[n, k] = st[3].long()
                if at is not None:                                               # (the state and the window behind a step, where somebody asked for them and nowhere else)
                    if at[k] >= 0:
                        c.intermediate_ssm[0, n, at[k]], phys[0, n, :, 3 * at[k]: 3 * at[k] + 3] = st[0].view(1, 4, 4), st[1]
                elif c.intermediate_ssm is not None:
                    c.intermediate_ssm[0, n, k] = st[0].view(1, 4, 4)
                else:                                                            # the ring is laid out by request rows
                    for t, x in zip((c.replayssm_d, c.replayssm_rawv, c.replayssm_k, c.replayssm_rawk), st[0].view(4, 4)):
                        t[0, slot, 0, k] = x
                    c.replayssm_g[0, slot, 0, k] = k
        return hid, hid @ self.out


@dataclasses.dataclass
class Metadata:
    mamba_cache_indices: torch.Tensor


class Backend:
    max_context_len = LONG

    def __init__(self, model):
        self.m, self._cuda_graph_metadata = model, {"the narrow round of one request": 1}
        self.linear_attn_backend, model.back = types.SimpleNamespace(forward_metadata=None, _translate_mamba_indices=lambda slots: slots), self

    def get_verify_buffers_to_fill_after_draft(self):
        return None, None

    def _formhp_commit_graph_run(self):
        pass

    def update_mamba_state_after_mtp_verify(self, last_correct_step_indices, mamba_track_indices, mamba_steps_to_track, model):
        p, c = self.m.p, self.m.p.mamba_pool.mamba_cache
        own = self.linear_attn_backend.forward_metadata.mamba_cache_indices.tolist()
        for n, k in enumerate(last_correct_step_indices.tolist()):
            for slot, step in [(own[n], k)] + ([(int(mamba_track_indices[n]), int(mamba_steps_to_track[n]))] if mamba_track_indices is not None else []):
                if step < 0:
                    continue
                assert slot >= 0
                at = step if (at := getattr(p.mamba_pool, "verify_places", None)) is None else int(at.of(torch.tensor([step])))
                if c.intermediate_ssm is not None:
                    S = c.intermediate_ssm[0, n, at].reshape(-1)
                else:
                    assert float(c.replayssm_g[0, self.m.slots[n], 0, step]) == step
                    S = torch.cat([t[0, self.m.slots[n], 0, step] for t in (c.replayssm_d, c.replayssm_rawv, c.replayssm_k, c.replayssm_rawk)])
                p.set(slot, [S.to(F64), c.intermediate_conv_window[0][0, n, at].to(F64), p.short_conv_pool.intermediate_conv_state[0, n, step].reshape(-1).to(F64),
                             p.ngram_pool.intermediate_context[n, step].to(F64)])


def _world(monkeypatch, rests, W, block, prefix=(132, 76, 200), keep=(), wide=True, seed=1, second=()):
    """``keep``: {request: behind how many of its rows the prefix tree keeps the state} or the requests it keeps it of at the end; ``second``: (request, behind so many rows) of the pass's second kept states."""
    keep = keep if isinstance(keep, dict) else {i: rests[i] for i in keep}
    pool = Pool(monkeypatch, block, W)                                           # (the block drafter's model keeps the ring, the chain's a state a step)
    m, g = Model(pool, W, seed), torch.Generator().manual_seed(100 + seed)
    cell, reqs, cow = 64, [], []
    for i, n in enumerate(rests):
        slot, ids = i + 1, torch.randint(1, V, (prefix[i] + n,), generator=g).tolist()
        pool.req_to_token[slot, :len(ids)] = torch.arange(cell, cell + len(ids))
        left = min(80, LONG - len(ids))
        pool.req_to_token[slot, len(ids):len(ids) + left] = torch.arange(3000, 3000 + left)      # what a request before it left there: cells of somebody else
        cell += -(-len(ids) // 64) * 64
        st = [torch.zeros(16, dtype=F64), torch.zeros((H, 3), dtype=F64), torch.zeros(16, dtype=F64), torch.zeros(2, dtype=F64)]
        for p in range(prefix[i]):
            st, _h = m.row(st, slot, p, ids[p])
        pool.set(SNAP + i, st)
        cow.append((SNAP + i, slot))
        r = Req(f"r{i}", "", ids, SamplingParams(temperature=0, max_new_tokens=4))
        r.req_pool_idx, r.mamba_last_track_seqlen = slot, prefix[i] + keep.get(i, n)
        reqs.append(r)
    ring = pool.kvp.qsa_key_state_buffer_pool[0]
    ring[7 * 12:] = 9.0                                                          # sessions beside it wait with open groups of theirs
    b = ScheduleBatch(reqs=reqs)
    b.forward_mode, b.device, b.cow, b.model_config = FB.ForwardMode.EXTEND, torch.device("cpu"), cow, types.SimpleNamespace(vocab_size=V, is_encoder_decoder=False)
    b.prefix_lens, b.extend_lens = list(prefix[:len(rests)]), list(rests)
    b.input_ids = torch.tensor([t for r, p in zip(reqs, b.prefix_lens) for t in r.origin_input_ids[p:]], dtype=torch.int64)
    b.req_pool_indices, b.seq_lens = torch.arange(1, len(rests) + 1), torch.tensor([p + n for p, n in zip(b.prefix_lens, rests)])
    b.orig_seq_lens, b.sampling_info, b.seq_lens_cpu = b.seq_lens.to(torch.int32), types.SimpleNamespace(grammars=None), b.seq_lens.clone()
    b.mamba_cow_src_indices, b.mamba_cow_dst_indices = (torch.tensor([x[k] for x in cow]) for k in (0, 1))
    b.out_cache_loc = torch.cat([pool.req_to_token[i + 1, p:p + n] for i, (p, n) in enumerate(zip(b.prefix_lens, rests))])
    b.mamba_track_indices, b.mamba_track_mask_cpu = torch.arange(KEEP, KEEP + len(rests)), [i in keep for i in range(len(rests))]
    b.pdflip_turn_tracks = TurnTracks(len(rests), need=("ple_conv", "ple_ngram")) if second else None
    for k, (i, rows) in enumerate(second):
        b.pdflip_turn_tracks.add(i, torch.tensor([KEEP + 4 + k]), prefix[i] + rows, prefix[i], rests[i])
    monkeypatch.setattr(T, "Backend", Backend)
    w = T.Worker(m, W, block)
    runner, graphs = w.target_worker.model_runner, w.graphs
    runner._maybe_execute_deferred_mamba_cow_and_clear = lambda fb: [pool.set(dst, pool.get(src)) for src, dst in fb.batch.cow]
    runner.token_to_kv_pool, runner.is_draft_model_runner = pool.kvp, False
    w.token_to_kv_pool_allocator = types.SimpleNamespace(get_kvcache=lambda: pool.kvp)
    graphs.model_runner, graphs.max_bs, graphs.speculative_num_draft_tokens, graphs.speculative_num_steps, graphs._wide_active = runner, 8, W, W - 1, None
    graphs.can_run_graph = lambda fb: len(fb.batch.spec_info.draft_token) == len(fb.batch.reqs) * graphs.num_tokens_per_bs
    if wide:
        graphs._formhp_wide = WR.Wide(graphs, 8 * W)
        graphs._formhp_wide.ready = True
    return w, b


@pytest.fixture(autouse=True)
def _mask(monkeypatch):
    monkeypatch.setattr(RM, "_WINDOW_MASKS", [torch.ones(64, dtype=torch.int8)])


def _both(monkeypatch, rests, W, block, **kw):
    (wa, ba), (wb, bb) = (_world(monkeypatch, rests, W, block, **kw) for _ in range(2))
    wb.batch = bb
    return wa, wb, ba, wa._target(ba), SR.read(wb, bb) if SR.ways(wb, bb) else wb._target(bb)                             # (the way itself, without the net under it: what lets a prompt in and what an error does is test_formhp_short_read's)


def _same(wa, wb, batch, ra, rb, atol=1e-9):
    a, b = wa.m.p, wb.m.p
    assert torch.allclose(ra.logits_output.next_token_logits, rb.logits_output.next_token_logits, atol=atol) and ra.next_token_ids.tolist() == rb.next_token_ids.tolist()
    assert torch.allclose(ra.logits_output.hidden_states, rb.logits_output.hidden_states, atol=atol)
    for x, y in ((a.mamba_pool.mamba_cache.temporal, b.mamba_pool.mamba_cache.temporal), (a.mamba_pool.mamba_cache.conv[0], b.mamba_pool.mamba_cache.conv[0]),
                 (a.short_conv_pool.conv_state, b.short_conv_pool.conv_state), (a.ngram_pool.context, b.ngram_pool.context)):
        assert torch.equal(x, y)                                                 # every slot: these requests', the sessions', the cache's snapshots, the ones kept for the tree
    assert torch.allclose(a.kv[1:], b.kv[1:], atol=atol) and torch.allclose(a.pooled[1:], b.pooled[1:], atol=atol)      # every cell and pooled key but the padding's own (cell 0): nobody else's was written
    for r, end in zip(batch.reqs, batch.seq_lens.tolist()):
        at = [r.req_pool_idx * 12 + p % 12 for p in range(end // 4 * 4, end)]
        assert torch.equal(a.kvp.qsa_key_state_buffer_pool[0][at], b.kvp.qsa_key_state_buffer_pool[0][at]) and torch.equal(a.kvp.qsa_rope_position_buffer[at], b.kvp.qsa_rope_position_buffer[at])      # the group that is open
    assert torch.equal(b.kvp.qsa_key_state_buffer_pool[0][7 * 12:], a.kvp.qsa_key_state_buffer_pool[0][7 * 12:])
    assert RM.window_masks()[0].tolist() == [1] * 64                             # all experts' rows open again


def _as_it_was(w, W):
    g, kvp, c = w.graphs, w.m.p.kvp, w.m.p.mamba_pool.mamba_cache
    assert (g.num_tokens_per_bs, g.speculative_num_draft_tokens, g.speculative_num_steps, g._wide_active) == (W, W, W - 1, None) and kvp.qsa_ring_depth == 12
    assert kvp.qsa_key_state_buffer_pool[0].shape[0] == ROWS * 12 and c.intermediate_conv_window[0].shape[2] == W and w.target_worker.model_runner.attn_backend._cuda_graph_metadata == {"the narrow round of one request": 1}
    if hasattr(w, "draft_worker"):
        assert (w.speculative_num_draft_tokens, w.speculative_num_steps, w.draft_worker.speculative_num_draft_tokens) == (W, W - 1, W)


@pytest.mark.parametrize("W, block", [(4, False), (8, True)], ids=["95B", "qwen"])
@pytest.mark.parametrize("n", [1, 2, 3, 7, 25, 31, 32, 33, 45, 63, 64])
def test_a_rest_in_wide_rounds_is_the_prompt_pass(n, W, block, monkeypatch):
    monkeypatch.setenv(SR.WAY_ENV, "wide")
    wa, wb, batch, ra, rb = _both(monkeypatch, [n], W, block, keep=(0,) if n % 2 else ())
    assert wb.passes == 0 and len(wb.windows) == -(-n // (8 * W))
    _same(wa, wb, batch, ra, rb)
    _as_it_was(wb, W)
    assert sum(wb.m.asked) == (n if n < 8 * W else 8 * W)                        # the last launch: no expert was asked for a row behind the end


@pytest.mark.parametrize("W, block", [(4, False), (8, True)], ids=["95B", "qwen"])
@pytest.mark.parametrize("rests, prefix", [([25, 63], (132, 76)), ([64, 3, 30], (132, 76, 200)), ([45, 37], (133, 78)), ([9, 9], (130, 131))])
def test_requests_one_after_the_other_and_groups_open_at_the_start(rests, prefix, W, block, monkeypatch):
    monkeypatch.setenv(SR.WAY_ENV, "wide")
    wa, wb, batch, ra, rb = _both(monkeypatch, rests, W, block, prefix=prefix, keep=(1,))
    assert wb.passes == 0 and all(len(x) == 1 for x in wb.windows)
    _same(wa, wb, batch, ra, rb)


@pytest.mark.parametrize("W, block", [(4, False), (8, True)], ids=["95B", "qwen"])
def test_65_rows_and_a_server_without_it(W, block, monkeypatch):
    wa, wb, batch, ra, rb = _both(monkeypatch, [65], W, block)
    assert wb.passes == 0
    _same(wa, wb, batch, ra, rb)
    for n, passes in ((3, 1), (25, 0)):                                          # nothing was recorded: stage 1 as before, a rest under its width takes the pass
        wa, wb, batch, ra, rb = _both(monkeypatch, [n], W, block, wide=False)
        assert wb.passes == passes
        _same(wa, wb, batch, ra, rb)


@pytest.mark.parametrize("W, block", [(4, False), (8, True)], ids=["95B", "qwen"])
@pytest.mark.parametrize("rests, keep, second", [([224], {0: 192}, [(0, 40), (0, 200)]), ([150], {0: 128}, [(0, 100), (0, 101), (0, 150)]), ([90, 70], {0: 64, 1: 64}, [(1, 3), (0, 64)]), ([20], {}, [(0, 7)])])
def test_every_kept_state_of_a_long_rest(rests, keep, second, W, block, monkeypatch):
    """A rest of several wide rounds, the prefix tree's state at the pass's grid and the second ones (a turn's start, two in one round, one at the same row) -- each the state behind exactly its row, as the pass
    leaves it; the plan is marked as fulfilled, so that the tree takes them."""
    monkeypatch.setenv(SR.WAY_ENV, "wide")
    wa, wb, batch, ra, rb = _both(monkeypatch, rests, W, block, keep=keep, second=second)
    more = 0 if block else {224: 0, 150: 1, 90: 0, 20: 0, 30: 3}[rests[0]]              # (a state a step: a round keeps one beside its last, where the tree wants two in one of them it is two rounds)
    assert wb.passes == 0 and len(wb.windows) == sum(-(-n // (8 * W)) for n in rests) + more
    _same(wa, wb, batch, ra, rb)
    tt = wb.batch.pdflip_turn_tracks
    assert tt.complete() and all(insert_verdict((t, s, tt, p, e))[0] for t, s, p, e in zip(tt.targets, tt.slots, tt.prefixes, tt.ext_lens))
    _as_it_was(wb, W)


def test_a_second_state_the_pass_would_not_write_is_not_written(monkeypatch):
    monkeypatch.setenv(SR.WAY_ENV, "wide")
    w, b = _world(monkeypatch, [70], 8, True, second=[(0, 30)])
    b.pdflip_turn_tracks.ext_lens[0] = 69                                        # planned for another pass
    before = w.m.p.get(KEEP + 4)
    SR.forward(w, b, w._target)
    assert w.passes == 0 and not b.pdflip_turn_tracks.done and all(torch.equal(x, y) for x, y in zip(before, w.m.p.get(KEEP + 4)))


def test_the_quickest_way_goes(monkeypatch):
    """The 95B's times: a round of its own 7.5 ms, a wide one of 32 rows 17.6 ms, a pass 85 ms."""
    cost = {("window", 1): 7.5, ("window", 2): 8.5, ("wide", 1): 17.6, ("pass", 64): 85.0, ("pass", 128): 250.0}
    c = SR._Cost()
    for k, v in cost.items():
        c.ms[k].extend([v] * SR.LEARN)                                            # (a way read less often goes first, to get a price at all)
    monkeypatch.setattr(SR, "COST", c)
    for rests, want in (([3], "1 x 32 rows"), ([8], "2 x 4 rows"), ([12], "1 x 32 rows"), ([32], "1 x 32 rows"), ([36], "1 x 4 rows + 1 x 32 rows"), ([45], "2 x 32 rows"), ([64], "2 x 32 rows"),
                        ([64, 64], "4 x 32 rows"), ([8, 8], "2 x 4 rows")):
        w, b = _world(monkeypatch, rests, 4, False)
        assert SR.refusal(w, b) is None and SR.said(SR.ways(w, b)[0], 4, WR.of(w.target_worker.model_runner)) == want, rests
        wa, wb, batch, ra, rb = _both(monkeypatch, rests, 4, False)
        _same(wa, wb, batch, ra, rb)
        for k in cost:
            c.ms[k].clear()
            c.ms[k].extend([cost[k]] * SR.LEARN)
        c.open.clear()
    c.ms[("pass", 64)].append(12.0)
    assert SR.refusal(*_world(monkeypatch, [45], 4, False)) == "the pass is quicker for so many rows"


def test_a_prompt_near_the_table_s_end_keeps_its_own_rounds(monkeypatch):
    w, b = _world(monkeypatch, [25], 8, True, prefix=(LONG - 60,))
    assert [k for way in SR.ways(w, b) for k, _p in way] == ["window"] * 4      # 64 rows would go beyond the cell table


def test_an_error_in_the_round_leaves_nothing_behind(monkeypatch):
    monkeypatch.setenv(SR.WAY_ENV, "wide")
    w, b = _world(monkeypatch, [25], 8, True)
    monkeypatch.setattr(w.m, "window", lambda win: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        SR.read(w, b)
    _as_it_was(w, 8)
    assert RM.window_masks()[0].tolist() == [1] * 64


@pytest.mark.parametrize("W, block", [(4, False), (8, True)], ids=["95B", "qwen"])
def test_what_the_commit_copies_as_it_stands_is_dense(W, block, monkeypatch):
    """fused_mamba_state_scatter_with_mask refuses a source with gaps or repeated rows ("src tensor must be contiguous")."""
    w, _b = _world(monkeypatch, [25], W, block)
    p = w.m.p
    with w.graphs._formhp_wide.shape():
        some = [t for t in (p.mamba_pool.mamba_cache.intermediate_ssm, p.short_conv_pool.intermediate_conv_state, p.ngram_pool.intermediate_context[None]) if t is not None]
        assert len(some) == 3 - block and all(t.is_contiguous() and t.shape[1] == 1 and t.shape[2] >= (8 * W if t is not p.mamba_pool.mamba_cache.intermediate_ssm else WR.STATES) for t in some)


@pytest.mark.parametrize("name", ["records too few", "the ring left where it is", "the table as it was", "the records' own shape"])
def test_mutants(name, monkeypatch):
    monkeypatch.setenv(SR.WAY_ENV, "wide")
    if name == "records too few":
        with pytest.raises(ValueError, match="100 steps do not fit into 9 rows of 8"):
            WR.one_row(torch.zeros(2, 9, 8, 3), 1, 2, 100)
        return
    if name == "the ring left where it is":
        monkeypatch.setattr(WR.Wide, "carry", lambda self, slot, end, back: None)
    elif name == "the table as it was":
        monkeypatch.setattr(WR.Wide, "around", lambda self, slot, start, rows, end, numbers, keep=(): self.shape(*numbers))
    else:
        real = WR.Wide.shape

        @contextlib.contextmanager
        def shape(self, *more):
            put, self.put = self.put, [x for x in self.put if x[1] != "_intermediate_conv_window_phys"]
            with real(self, *more):
                yield
            self.put = put

        monkeypatch.setattr(WR.Wide, "shape", shape)
    with pytest.raises((AssertionError, IndexError, RuntimeError)):
        wa, wb, batch, ra, rb = _both(monkeypatch, [27], 8, True, prefix=(134,))
        _same(wa, wb, batch, ra, rb)


# -- the recording --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_boot_records_it_behind_the_round_s_own_widths(monkeypatch, caplog):
    from flliper.srt import formhp_worker_forward as wf
    from flliper.srt.model_executor.runner import decode_cuda_graph_runner as DG

    w, _b = _world(monkeypatch, [25], 8, True, wide=False)
    g, seen, hook = w.graphs, [], types.SimpleNamespace(max_rows=64)
    model = torch.nn.ModuleList([torch.nn.Linear(1, 1), torch.nn.Identity()])
    model[1].query_chunk = 128                                                   # a mixer that scores step by step (the 95B's)
    r, commits, state = g.model_runner, [], w.m.p.mamba_pool.mamba_cache.temporal.clone()
    r.spec_algorithm, r.model, r.tp_group, r.device = types.SimpleNamespace(is_speculative=lambda: True), model, None, torch.device("cpu")
    commit = r.attn_backend.update_mamba_state_after_mtp_verify
    r.attn_backend.linear_attn_backend.forward_metadata = Metadata(torch.tensor([1]))      # (the recording's)

    def said(**kw):
        commits.append((g.num_tokens_per_bs, kw["last_correct_step_indices"].tolist(), None if kw["mamba_track_indices"] is None else kw["mamba_track_indices"].tolist()))
        commit(**kw)

    r.attn_backend.update_mamba_state_after_mtp_verify = said
    monkeypatch.setattr(wf, "formhp_graph_hooks", lambda runner: hook)
    monkeypatch.setattr(DG.torch_compile_decoration, "patch_model", lambda *a, **k: contextlib.nullcontext("forward"))
    label = types.MethodType(DG.DecodeCudaGraphRunner._wl_variant_label, g)
    g._lane_verify_active = g._lane_draft_capture = g._wl_block_graph = g._sess_block_graph = None
    g.capture_one_shape = lambda size, forward, stream, name: seen.append((size, name, label(None), g.num_tokens_per_bs, w.m.p.kvp.qsa_ring_depth, model[1].query_chunk))
    WR.capture(g, None)
    assert commits == [(64, [-1], None), (64, [-1], [-1])] and torch.equal(state, w.m.p.mamba_pool.mamba_cache.temporal) and model[1].query_chunk == 128      # the commit's kernels are there, nothing moved
    assert seen == [(1, "wide64", "wide64", 64, 68, 8)] and WR.of(g.model_runner).W == 64 and label(None) is None      # recorded and asked for under one name
    _as_it_was(w, 8)
    for env, rows, draft, want in (("0", 64, False, 0), ("1", 64, False, 64), ("1", 48, False, 48), ("32", 64, False, 32), ("", 64, True, 0), ("", 8, False, 0), ("9", 64, False, 0), ("x", 48, False, 48)):
        monkeypatch.setenv(WR.ENV, env)
        hook.max_rows, g.model_runner.is_draft_model_runner = rows, draft
        assert WR.rows_for(g) == want, (env, rows, draft)
    hook.max_rows, g.model_runner.is_draft_model_runner = 64, False
    monkeypatch.setenv(WR.ENV, "")
    del g._formhp_wide
    g.capture_one_shape = lambda *a: 1 / 0
    WR.capture(g, None)
    assert WR.of(g.model_runner) is None and "NOT recorded (ZeroDivisionError" in caplog.text
    _as_it_was(w, 8)


# -- what it asks of the kernels, and what the plan books for it -----------------------------------------------------------------------------------------------------------------------------------
def test_the_selection_kernel_gets_groups_of_eight():
    from flliper.srt.layers.attention.qsa import mqa
    from flliper.srt.layers.attention.qsa import qsa_indexer as QI

    fb = lambda bs, k: types.SimpleNamespace(batch_size=bs, spec_info=types.SimpleNamespace(draft_token_num=k))  # noqa: E731
    ask = lambda bs, k, rows: QI.QSAIndexer._verify_groups(fb(bs, k), types.SimpleNamespace(), rows, "cpu")  # noqa: E731
    (wide, most), (eight, also) = ask(1, 64, 64), ask(8, 8, 64)
    assert most == also == 8 and wide.tolist() == eight.tolist() == list(range(0, 65, 8))                      # the launch of eight sessions, one kernel for both
    assert ask(1, 32, 32)[0].tolist() == [0, 8, 16, 24, 32] and ask(1, 12, 12) == (None, None) and ask(1, 64, 60) == (None, None) and ask(2, 3, 6)[1] == 3
    # every row of a group is scored over the page table of the group's first row: all are the one request's
    q, k = torch.randn(64, 2, 8), torch.randn(40, 16, 1, 8)
    table, lens = torch.arange(40)[None].expand(64, 40).to(torch.int32), torch.arange(500, 564, dtype=torch.int32)
    a = mqa.qsa_mqa_decode(q, k, table, lens, 640, qo_indptr=wide, max_q_len=8)
    assert torch.equal(a, mqa.qsa_mqa_decode(q, k, table[:1].expand(64, 40), lens, 640))


def test_a_wide_window_s_kernel_shape_is_not_probed(monkeypatch):
    from flliper.srt.layers import gdn_core_tune as GT

    assert [GT.wide_shape(n) for n in (1, 4, 8, 16)] == [None] * 4 and [GT.wide_shape(n) for n in (17, 32, 33, 64, 100)] == [GT.WIDE_SHAPES[k] for k in (32, 32, 64, 64, 64)]
    monkeypatch.setattr(GT, "on", lambda: True)
    monkeypatch.setattr(GT, "tune", lambda c: pytest.fail("eleven compilations at the start"))
    q = types.SimpleNamespace(is_cuda=True)
    assert GT.resolve({"q": q, "max_spec_len": 64}) == GT.WIDE_SHAPES[64]


def test_the_plan_books_it_for_both_models(monkeypatch):
    from flliper.srt import formhp_plan as FP

    monkeypatch.delenv(WR.ENV, raising=False)
    on = FP.host_post_pool_items_mib()
    monkeypatch.setenv(WR.ENV, "0")
    off = FP.host_post_pool_items_mib()
    assert FP.wide_round_mib() == 0 and {k: v for k, v in on.items() if k not in off} == {FP.WIDE_ROUND_ITEM: WR.BOOK_MIB} and all(on[k] == v for k, v in off.items())
    from flliper.srt import formhp_vram_ledger as VL

    assert VL._RUNTIME_ITEM_PHASE[FP.WIDE_ROUND_ITEM] == "capture"


def test_beside_blocks_that_run_their_mixer_beside_the_experts(monkeypatch):
    """The 95B's state (formhp_window_fork): a boot with both orders recorded replays the wide round under its own label, and a kernel gone astray in its recording switches the fork off and records it again."""
    from flliper.srt.model_executor.runner import decode_cuda_graph_runner as DG

    R = DG.DecodeCudaGraphRunner
    if not hasattr(R, "_fork_stray"):
        pytest.skip("this tree's blocks do not fork")
    said, off = [], []
    fork = types.SimpleNamespace(arm=lambda: 0, note_replay=lambda a, two=False: said.append((a, two)), off_why=lambda: off[-1] if off else None, off=off.append)
    g = types.SimpleNamespace(_fork_orders={1: (1, 0)}, _fork_of=fork, _wide_active=64, _replay_graph_key=types.SimpleNamespace(size=1, stream_idx=None, variant_label="wide64"),
                              _make_graph_key=lambda size, stream, label: types.SimpleNamespace(size=size, stream_idx=stream, variant_label=label))
    R._pick_fork_order(g)
    assert g._replay_graph_key.variant_label == "wide64" and said == [(1, False)]
    g._wide_active = None
    R._pick_fork_order(g)
    assert g._replay_graph_key.variant_label == DG._fork.INLINE and said[-1] == (0, True)
    w, _b = _world(monkeypatch, [25], 8, True, wide=False)
    seen, strays = [], [(fork, 36, "a kernel of layer 3"), (fork, 36, "")]
    monkeypatch.setattr(DG._fork, "recorded", lambda: strays.pop(0))
    monkeypatch.setattr(WR, "rows_for", lambda graphs: 64)
    monkeypatch.setattr(DG.torch_compile_decoration, "patch_model", lambda *a, **k: contextlib.nullcontext("forward"))
    monkeypatch.setattr(WR.Wide, "warm_commit", lambda self: None)
    w.graphs.model_runner.tp_group = None
    w.graphs._fork_stray, w.graphs.capture_one_shape = types.MethodType(R._fork_stray, w.graphs), lambda size, forward, stream, label: seen.append(label)
    WR.capture(w.graphs, None)
    assert seen == ["wide64", "wide64"] and off == ["a kernel of layer 3, the wide round"] and w.graphs._formhp_wide.ready
