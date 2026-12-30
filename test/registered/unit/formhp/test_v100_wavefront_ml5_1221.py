"""v100 wavefront port.

The profile prof_kalt2210 put 22.7 ms per 1k prefill tokens of the 5090's idle on the MoE windows' wait for the 3080s' partials, and every
Mistral pass said ``FORMHP-PFOVERLAP ... mode=sequential reason=not_offered``: the wavefront (formhp_pf_overlap.py) existed, the model never
offered a cut. ``MistralLarge5TextModel.pool_body`` now runs a Form B prefill chunk as K token ranges (``_formb_wavefront``) and
``formhp_host_routed`` hands a range's window to ``moe_forward_wavefront``.

On the CPU, with the REAL protocol of the WP11 rig (host runtime, two peer threads with the flag loop, exchange v2 over the fake fabric, the
door poller) as the MoE windows and the REAL Mistral blocks (GDP mixers on the runtime's state pool, sparse MQA on the K/V pool, the hybrid
attention backend; the rig's 4 layers = the model's 4 MoE blocks; the window's rows made exact as the rig's experts want them):

  * the wavefront chunk = the same rows as consecutive chunked-prefill chunks at the same cuts, BIT FOR BIT -- the hidden rows of the
    chunk, every GDP state / conv tail of the request's slot, its K/V rows and indexer keys; 2 and 3 ranges;
  * the order is load-bearing: MUTANT range B's GDP mixer of ONE block on the state as it was before range A's mixer of that block (B
    before A in one layer), and MUTANT range B's attention of one block without range A's K/V rows of that block -- both differ;
  * the protocol: one wavefront round on the rig (``mode=wavefront``, every window split), host and peers agree on every sequence number;
  * a chunk the wavefront cannot cut (one sub-chunk) runs the sequential loop; the switch off runs it as well;
  * the route rows of a window are the calling range's (a context variable: the ranges are greenlets on one thread).
"""
from __future__ import annotations

import contextlib
import dataclasses
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
import formhp_wp11_kit as kit  # noqa: E402
import nc_ref as R  # noqa: E402
import test_mistral_large_5_1219 as ML5T  # noqa: E402

from flliper.srt import formhp_pf_overlap as pfo  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="stage-a-test-cpu")

#: 7 blocks: GDP + dense, sparse MQA + MoE, GDP + MoE, GDP, sparse MQA + MoE, GDP + MoE, GDP + dense -- 4 MoE blocks = the rig's 4 layers
PATTERN = "M-*EMEM*EMEM-"
CTX = 96


class FakeColdStream:
    """The host card's cold stream on the rig (test_formhp_pfovl_1026's): the CPU arena's reference partial, stream-all from 0 rows."""

    runs_on_gpu = True
    stream_all_min = 0

    def __init__(self, rig):
        self.apply = rig.arenas[fw.TIER_CPU].apply

    def __call__(self, layer, h, slots, w):
        return fw.reference_masked_partial(self.apply, layer, h, slots, w)

    def take_times(self):
        return {"cold_h2d": 4.0, "cold_wait": 1.0, "cold_compute": 0.5}


@pytest.fixture
def rigs():
    import test_formhp_worker_forward_wp11 as wp11

    made = []

    def make():
        r = wp11.Rig(peer_deadline_s=60.0)       # (2.0 s: a full box gives up the stand-in peers between two layers, then the host waits for nobody)
        r.host.cold_stream = FakeColdStream(r)
        r.lines = []
        if r.host.prefillclock is not None:
            r.host.prefillclock.emit = lambda line: None
        r.host.pfpy = None
        if r.host.pfovl is not None:
            r.host.pfovl.emit = r.lines.append
        made.append(r)
        return r

    yield make
    for r in made:
        r.stop.set()
        for t in r.threads:
            t.join(10.0)


@pytest.fixture(scope="module", params=["plain", "streamed"])
def world(request):
    """The small Mistral model (float32) on the runtime's pools with the hybrid backend, its 4 MoE blocks marked as the Form B host's.
    ``streamed``: the K / V rows in HOST RAM behind a resident ring (formhp_kvstream, the operation's form): a prefill chunk's attention
    gathers the cells it picks from the host copy (the stage) -- range B's gather must see range A's rows of the same block."""
    from flliper.srt.configs.mamba_utils import Mamba2StateDType
    from flliper.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend
    from flliper.srt.layers.attention.linear.gdp_backend import GDPAttnBackend
    from flliper.srt.layers.attention.sparse_mqa_backend import SparseMqaAttnBackend
    from flliper.srt.mem_cache.memory_pool import HybridReqToTokenPool
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import SparseMqaTokenToKVPool

    torch.manual_seed(5)
    params = R.small_params(pattern=PATTERN)
    cfg, model, _ = ML5T.build(params, R.random_weights(params, seed=11), torch.float32)
    moes = [i for i in model.block_ids if model.blocks[str(i)].spec.ffn == M.FFN_MOE]
    assert len(moes) == kit.L and int(cfg.n_routed_experts) == kit.E and int(cfg.num_experts_per_tok) == kit.K
    for o, b in enumerate(moes):
        model.blocks[str(b)].moe.formb_ordinal = o
    cp = dataclasses.replace(cfg.mamba2_cache_params, dtype=Mamba2StateDType(conv=torch.float32, temporal=torch.float32))
    r2t = HybridReqToTokenPool(size=6, mamba_size=10, mamba_spec_state_size=4, max_context_len=CTX, device="cpu", enable_memory_saver=False,
                               cache_params=cp, mamba_layer_ids=cfg.gdp_layer_ids, enable_mamba_extra_buffer=False,
                               speculative_num_draft_tokens=4, speculative_eagle_topk=1)
    full_cls = None
    if request.param == "streamed":
        from flliper.srt import formhp_kvstream as ks
        from flliper.srt.mem_cache.sparse_mqa_kv_pool import stream_cap

        ks.configure(8, stream_cap(cfg.index_topk))
        full_cls = ks.pool_class()
    pool = SparseMqaTokenToKVPool(sparse_mqa_index_head_dim=cfg.index_head_dim, size=1024, dtype=torch.float32, page_size=1, head_num=1,
                                  head_dim=cfg.head_dim, full_attention_layer_ids=cfg.full_attention_layer_ids, device="cpu",
                                  mamba_pool=r2t.mamba_pool, full_kv_pool_class=full_cls)
    assert bool(getattr(pool.full_kv_pool, "kv_streamed", False)) == (request.param == "streamed")
    runner = type("Runner", (), dict(device="cpu", is_draft_worker=False, req_to_token_pool=r2t, token_to_kv_pool=pool,
                                     server_args=type("SA", (), dict(speculative_eagle_topk=1, enable_unified_memory=False))()))()

    def factory():
        return HybridLinearAttnBackend(SparseMqaAttnBackend(runner), GDPAttnBackend(runner), cfg.full_attention_layer_ids)

    g = torch.Generator().manual_seed(7)
    tokens = torch.randint(0, R.Cfg.from_params(params).vocab_size, (64,), generator=g)
    yield dict(cfg=cfg, model=model, r2t=r2t, pool=pool, factory=factory, backend=factory(), tokens=tokens, form=request.param)
    if request.param == "streamed":
        from flliper.srt import formhp_kvstream as ks

        ks._reset_for_tests()


@pytest.fixture
def env(world, monkeypatch):
    """The Form B host's seams on the CPU: the host runtime is the rig in CUR[0], Form B is on, the child backends come from the factory,
    the window's rows are made exact (the rig's integer experts: the latent's first kit.H columns rounded to small integers, dyadic
    weights -- grouping and summation order then cannot move a bit, as in test_formhp_pfovl_1026's toy)."""
    cur = [None]
    monkeypatch.setattr(fw, "get_formhp_host_runtime", lambda: cur[0])
    monkeypatch.setattr(fw, "formhp_active", lambda: True)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", raising=False)
    pfo.set_backend_factory(world["factory"])
    pfo.reset_range_policy(probe_every=0)

    def exact_window(self, latent, ids, w):
        lat = torch.clamp(torch.round(latent.float()[:, :kit.H] * 2.0), -3, 3).to(kit.DT).contiguous()
        out = fw.formhp_host_routed(self.formb_ordinal, lat, ids, torch.round(w.float() * 8.0) / 8.0,
                                    route_rows=fw.window_route_rows()).float()
        return torch.cat([out, torch.zeros(out.shape[0], int(latent.shape[1]) - kit.H)], dim=1)

    monkeypatch.setattr(M.LatentShortcutMoE, "routed_formb", exact_window)
    r2t = world["r2t"]
    for r in (1, 2, 3):
        r2t.req_index_to_mamba_index_mapping[r] = r + 3
        r2t.req_to_token[r] = 300 * r + 7 + torch.arange(CTX, dtype=r2t.req_to_token.dtype)   # scattered: slot != position
    c = r2t.mamba_pool.mamba_cache
    c.temporal.normal_()                                   # a slot's old content must not matter to a fresh request
    c.conv[0].normal_()
    yield types_ns(cur=cur, **world)
    pfo.set_backend_factory(None)


def types_ns(**kw):
    import types

    return types.SimpleNamespace(**kw)


def _fb(e, r, start, n):
    from flliper.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    ids = e.tokens[start: start + n]
    fb = ForwardBatch(forward_mode=ForwardMode.EXTEND, batch_size=1, input_ids=ids, req_pool_indices=torch.tensor([r]),
                      seq_lens=torch.tensor([start + n]), out_cache_loc=e.r2t.req_to_token[r, start: start + n].to(torch.int64),
                      seq_lens_sum=start + n)
    fb.positions = start + torch.arange(n)
    fb.extend_seq_lens, fb.extend_prefix_lens = torch.tensor([n]), torch.tensor([start])
    fb.extend_seq_lens_cpu, fb.extend_prefix_lens_cpu = [n], [start]
    fb.extend_start_loc = torch.tensor([0])
    fb.seq_lens_cpu = torch.tensor([start + n])
    return fb


def _body(e, r, start, n):
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

    fb = _fb(e, r, start, n)
    e.backend.init_forward_metadata(fb)
    with forward_context(ForwardContext(attn_backend=e.backend)):
        return e.model.pool_body(fb.input_ids, fb.positions, fb, None)


def _state(e, r, n):
    c = e.r2t.mamba_pool.mamba_cache
    m = int(e.r2t.req_index_to_mamba_index_mapping[r])
    slots = e.r2t.req_to_token[r, :n].to(torch.int64)
    kv = e.pool.full_kv_pool
    if getattr(kv, "kv_streamed", False):                 # the host copies (the ring holds what the decode made resident)
        rows = [ls.gather_rows(slots, half, count_bytes=False).clone() for ls in kv.layer_streams for half in ("k", "v")]
    else:
        rows = [b[slots].clone() for b in list(kv.k_buffer) + list(kv.v_buffer)]
    rows += [b[slots].clone() for b in e.pool.index_k_buffer_pool]
    return [c.temporal[:, m].clone(), c.conv[0][:, m].clone()] + rows


def _chunks(e, rig, r, T, cuts, monkeypatch):
    """The reference: the same rows as consecutive chunked-prefill chunks at ``cuts`` (the wavefront switched off), one rig round each."""
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP", "0")
    e.cur[0] = rig.host
    b = [0] + list(cuts) + [T]
    out = torch.cat([_body(e, r, x, y - x) for x, y in zip(b[:-1], b[1:])])
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP")
    return out


def _wave(e, rig, r, T):
    e.cur[0] = rig.host
    return _body(e, r, 0, T)


# ---------------------------------------------------------------------------------------------------------------------------- exactness
@pytest.mark.parametrize("T,ranges", [(24, 0), (40, 0), (40, 3)])
def test_the_wavefront_chunk_is_the_chunked_prefill_bit_for_bit(env, rigs, monkeypatch, T, ranges):
    if ranges:
        monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", str(ranges))
    r_seq, r_wf = rigs(), rigs()
    cuts = r_wf.host.range_cuts(T)
    assert cuts and r_wf.host.split_refusal(T) is None and len(cuts) + 1 == (ranges or 2), cuts
    h_ref = _chunks(env, r_seq, 1, T, cuts, monkeypatch)
    with fw.CollectiveTrace(forbid=True).active() as trace:
        h_wf = _wave(env, r_wf, 2, T)
    assert trace.ops == []
    assert h_wf.shape == h_ref.shape and torch.equal(h_wf, h_ref), float((h_wf - h_ref).abs().max())
    for i, (a, b) in enumerate(zip(_state(env, 1, T), _state(env, 2, T))):
        assert torch.equal(a, b), f"state part {i}: the wavefront left another state than the chunked prefill"
    r_seq.close()
    r_wf.close()
    fw.check_flag_agreement(r_wf.traces[0], {kit.P1: r_wf.traces[kit.P1], kit.P2: r_wf.traces[kit.P2]}, kit.L)
    assert r_wf.host.round_no == 1 and r_seq.host.round_no == len(cuts) + 1
    lines = [ln for ln in r_wf.lines if "mode=wavefront" in ln]
    assert len(lines) == 1, r_wf.lines
    assert f" tokens={T} " in lines[0] and f" windows={kit.L} split={kit.L} joined=0 " in lines[0], lines[0]
    assert f"ranges={len(cuts) + 1}" in lines[0], lines[0]


def test_the_unsplit_chunk_is_close_and_one_sub_chunk_runs_sequentially(env, rigs, monkeypatch):
    r_one, r_wf, r_small = rigs(), rigs(), rigs()
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP", "0")
    env.cur[0] = r_one.host
    h_one = _body(env, 1, 0, 24)                                           # the unsplit chunk (sequential loop)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP")
    h_wf = _wave(env, r_wf, 2, 24)
    # another chunking of the same rows: the same values up to the float order of the dense products (no bit claim)
    assert torch.allclose(h_wf, h_one, rtol=1e-4, atol=1e-5), float((h_wf - h_one).abs().max())
    # one sub-chunk (8 rows): no cut, the sequential loop, the reason named on the round's line
    env.cur[0] = r_small.host
    assert r_small.host.split_refusal(8) == "one_sub_chunk"
    h8 = _body(env, 3, 0, 8)
    assert torch.allclose(h8, h_one[:8], rtol=1e-4, atol=1e-5)
    for r in (r_one, r_wf, r_small):
        r.close()
    assert any("mode=sequential" in ln for ln in r_small.lines) and not any("mode=wavefront" in ln for ln in r_small.lines)
    assert any("mode=sequential" in ln for ln in r_one.lines)


# ------------------------------------------------------------------------------------------------ a pass with a turn anchor (nemochonk-1222)
TURN_SLOT, OWN_SLOT = 8, 9


def _with_tracks(e, fb, turn_at, own_at=None):
    """What the scheduler puts on a pass that anchors a turn: the second track (the state after ``turn_at`` tokens goes to TURN_SLOT) and, with ``own_at``, the row's own one."""
    from flliper.srt.pdflip.turn_anchor import TurnTracks

    p, n = int(fb.extend_prefix_lens_cpu[0]), int(fb.extend_seq_lens_cpu[0])
    tt = TurnTracks(1)
    tt.add(0, torch.tensor([TURN_SLOT]), turn_at, p, n)
    fb.pdflip_turn_tracks = tt
    if own_at is not None:
        fb.mamba_track_mask, fb.mamba_track_seqlens = torch.tensor([True]), torch.tensor([own_at])
        fb.mamba_track_indices = torch.tensor([OWN_SLOT])
        fb.mamba_track_mask_cpu, fb.mamba_track_seqlens_cpu = [True], [own_at]
    return tt


def _slot(e, i):
    c = e.r2t.mamba_pool.mamba_cache
    return c.temporal[:, i].clone(), c.conv[0][:, i].clone()


def _turn_pass(e, rig, r, T, turn_at, own_at, monkeypatch):
    """The whole pass through the serving body, with its tracks: (hidden rows, the descriptor)."""
    from flliper.srt import runtime_context as rc
    from flliper.srt.model_executor import forward_batch_info as fbi
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

    for mod in (rc, fbi):
        monkeypatch.setattr(mod, "get_server_args", lambda: types_ns(mamba_cache_chunk_size=8))    # the snapshot chunk of the row's own track
    c = e.r2t.mamba_pool.mamba_cache
    c.temporal[:, [TURN_SLOT, OWN_SLOT]] = 77.0                                 # what must be gone afterwards
    c.conv[0][:, [TURN_SLOT, OWN_SLOT]] = 77.0
    e.cur[0] = rig.host
    fb = _fb(e, r, 0, T)
    tt = _with_tracks(e, fb, turn_at, own_at)
    e.backend.init_forward_metadata(fb)
    with forward_context(ForwardContext(attn_backend=e.backend)):
        return e.model.pool_body(fb.input_ids, fb.positions, fb, None), tt


def _prefix_state(e, rigs, r, n, monkeypatch):
    """What an anchor after ``n`` tokens has to hold: the state a pass of exactly those tokens leaves (sequential, a request of its own)."""
    rig = rigs()
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP", "0")
    e.cur[0] = rig.host
    _body(e, r, 0, n)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP")
    rig.close()
    return _slot(e, int(e.r2t.req_index_to_mamba_index_mapping[r]))


@pytest.mark.parametrize("ranges", [2, 3])
@pytest.mark.parametrize("where", ["first", "before the cut", "on the cut", "behind the cut", "last"])
def test_a_pass_with_a_turn_anchor_overlaps_and_its_anchor_holds_the_state_of_its_tokens(env, rigs, monkeypatch, where, ranges):
    T = 40
    if ranges == 3:
        monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", "3")
    r_seq, r_wf = rigs(), rigs()
    cuts = r_wf.host.range_cuts(T)
    at = {"first": 1, "before the cut": cuts[0] - 1, "on the cut": cuts[0], "behind the cut": cuts[-1] + 1, "last": T}[where]
    want = _prefix_state(env, rigs, 3, at, monkeypatch)
    h_ref = _chunks(env, r_seq, 1, T, cuts, monkeypatch)
    for own_at, own_state in ((None, None), (17, 16), (39, 32)):                 # the row's own track in the first or the last range, or none
        rig = r_wf if own_at is None else rigs()
        h, tt = _turn_pass(env, rig, 2, T, at, own_at, monkeypatch)
        assert torch.allclose(h, h_ref, rtol=1e-3, atol=1e-4)                    # the range with the anchor rounds its products in other parts, no more
        assert tt.complete() and len(tt.parts) == 2 and tt.written() == {"gdn"}, (own_at, rig.lines)
        for got, ref in zip(_slot(env, TURN_SLOT), want):
            assert torch.allclose(got, ref, rtol=1e-3, atol=1e-4), (where, own_at, float((got - ref).abs().max()))
        if own_at is not None:
            for got, ref in zip(_slot(env, OWN_SLOT), _prefix_state(env, rigs, 3, own_state, monkeypatch)):
                assert torch.allclose(got, ref, rtol=1e-3, atol=1e-4)
        rig.close()
        assert sum("mode=wavefront" in ln for ln in rig.lines) == 1 and not any("turn_tracks" in ln for ln in rig.lines), rig.lines
    r_seq.close()


def test_mutant_an_anchor_one_row_off_or_in_no_range_is_caught(env, rigs, monkeypatch):
    from flliper.srt.pdflip import turn_anchor as ta

    T, r_wf = 40, rigs()
    cut = r_wf.host.range_cuts(T)[0]
    want = _prefix_state(env, rigs, 3, cut + 3, monkeypatch)
    orig = ta.TurnTracks.cut

    def off_by_one(self, m):
        a, b = orig(self, m)
        b.targets = [t + 1 for t in b.targets]
        return a, b

    monkeypatch.setattr(ta.TurnTracks, "cut", off_by_one)
    _h, tt = _turn_pass(env, r_wf, 2, T, cut + 3, None, monkeypatch)
    assert tt.complete() and not torch.allclose(_slot(env, TURN_SLOT)[0], want[0], rtol=1e-3, atol=1e-4)

    monkeypatch.setattr(ta.TurnTracks, "cut", orig)                             # the range's backend finds another geometry: it writes nothing
    monkeypatch.setattr(ta, "forward_rows", lambda fb: None if getattr(fb.pdflip_turn_tracks, "piece", False) else fb.pdflip_turn_tracks)
    r2 = rigs()
    _h, tt = _turn_pass(env, r2, 2, T, cut + 3, 39, monkeypatch)
    assert "gdn" in tt.done and not tt.complete()                               # the whole batch's own mark is not enough: the slot was never written
    assert float(_slot(env, TURN_SLOT)[0].min()) == 77.0
    assert ta.insert_verdict((cut + 3, torch.tensor([TURN_SLOT]), tt, 0, T)) == (False, "unmarked:gdn")
    r_wf.close()
    r2.close()


def test_the_switch_the_self_test_and_another_backend_keep_such_a_pass_sequential(env, rigs, monkeypatch):
    T = 40
    monkeypatch.setattr(pfo, "_TURN_CUT", dict(pfo._TURN_CUT))
    want = _prefix_state(env, rigs, 3, 21, monkeypatch)
    for off in ("switch", "self-test", "backend"):
        pfo._TURN_CUT.update(backend=off != "backend", off="a state differs" if off == "self-test" else None)
        monkeypatch.setenv(pfo.TURN_ENV, "0" if off == "switch" else "1")
        rig = rigs()
        _h, tt = _turn_pass(env, rig, 2, T, 21, 39, monkeypatch)
        rig.close()
        assert any("mode=sequential" in ln and "reason=field:pdflip_turn_tracks" in ln for ln in rig.lines), (off, rig.lines)
        assert tt.complete() and tt.parts == () and torch.allclose(_slot(env, TURN_SLOT)[0], want[0], rtol=1e-3, atol=1e-4)
    from flliper.srt import formhp_pf2b_switches as S

    assert pfo.TURN_ENV in S.NAMES


def test_a_refusal_behind_the_cut_leaves_the_anchor_to_the_whole_pass(env, rigs, monkeypatch):
    """The descriptor was cut, then a child's backend refused: the sequential pass writes the anchor and says so."""
    from flliper.srt.layers.attention.linear.gdp_backend import GDPAttnBackend

    orig = GDPAttnBackend.init_forward_metadata

    def refuse(self, fb):
        if getattr(getattr(fb, "pdflip_turn_tracks", None), "piece", False):
            raise RuntimeError("no room for the child")
        return orig(self, fb)

    monkeypatch.setattr(GDPAttnBackend, "init_forward_metadata", refuse)
    want = _prefix_state(env, rigs, 3, 21, monkeypatch)
    rig = rigs()
    _h, tt = _turn_pass(env, rig, 2, 40, 21, 39, monkeypatch)
    rig.close()
    assert any("reason=child_metadata" in ln for ln in rig.lines), rig.lines
    assert tt.parts == () and tt.complete() and torch.allclose(_slot(env, TURN_SLOT)[0], want[0], rtol=1e-3, atol=1e-4)


# ---------------------------------------------------------------------------------------------------------------------------- mutants
def _gdp_block(e):
    return next(i for i in e.model.block_ids if i > 1 and isinstance(e.model.blocks[str(i)].mixer, M.GDPMixer))


def _attn_block(e):
    return next(i for i in e.model.block_ids if isinstance(e.model.blocks[str(i)].mixer, M.SparseMQAMixer))


def test_mutant_range_b_before_range_a_in_one_gdp_block_is_caught(env, rigs, monkeypatch):
    """B's GDP mixer of ONE block on the state as it was before A's mixer of that block wrote it (the order a broken driver gives)."""
    from flliper.srt.layers.attention.linear.gdp_backend import GDPAttnBackend

    r_seq, r_mut = rigs(), rigs()
    cuts = r_mut.host.range_cuts(24)
    h_ref = _chunks(env, r_seq, 1, 24, cuts, monkeypatch)
    layer0 = _gdp_block(env)
    orig = GDPAttnBackend.forward_extend
    snap = {}

    def b_before_a(self, layer, forward_batch, mixed_qkv=None, **kw):
        if int(layer.layer_id) == layer0 and pfo.current() is not None:
            cache = self._layer(layer.layer_id)
            idx = self.forward_metadata.mamba_cache_indices
            if int(forward_batch.extend_prefix_lens_cpu[0]) == 0:          # range A: the slot as it was before A's mixer
                snap["t"], snap["c"] = cache.temporal[idx].clone(), cache.conv[0][idx].clone()
            elif "t" in snap:                                               # range B reads it -- B before A in this block
                cache.temporal[idx], cache.conv[0][idx] = snap["t"], snap["c"]
        return orig(self, layer, forward_batch, mixed_qkv=mixed_qkv, **kw)

    monkeypatch.setattr(GDPAttnBackend, "forward_extend", b_before_a)
    h_mut = _wave(env, r_mut, 2, 24)
    assert "t" in snap
    assert not torch.equal(h_mut[cuts[0]:], h_ref[cuts[0]:]), "the comparison must see B before A in one GDP block"
    assert torch.equal(h_mut[: cuts[0]], h_ref[: cuts[0]]), "range A itself is untouched"
    r_seq.close()
    r_mut.close()


def test_mutant_range_b_attends_without_range_a_rows_in_one_block_is_caught(env, rigs, monkeypatch):
    """B's attention of ONE block without A's K/V rows of that block (they are written after B read them)."""
    from flliper.srt.layers.attention.sparse_mqa_backend import SparseMqaAttnBackend

    if env.form == "streamed":
        pytest.skip("the plain pool's K/V buffers are what this mutant hides; the streamed form reads host copies (its exactness case runs)")

    r_seq, r_mut = rigs(), rigs()
    cuts = r_mut.host.range_cuts(24)
    h_ref = _chunks(env, r_seq, 1, 24, cuts, monkeypatch)
    layer0 = _attn_block(env)
    orig = SparseMqaAttnBackend.forward_extend
    seen = []

    def b_without_a(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kw):
        p = int(forward_batch.extend_prefix_lens_cpu[0])
        if int(layer.layer_id) != layer0 or pfo.current() is None or p == 0:
            return orig(self, q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kw)
        r = int(forward_batch.req_pool_indices[0])
        a_slots = self.req_to_token_pool.req_to_token[r, :p].to(torch.int64)
        keep = [(t, t[a_slots].clone()) for t in _layer_bufs(self.token_to_kv_pool, layer.layer_id)]
        for t, _rows in keep:
            t[a_slots] = 0
        seen.append(p)
        try:
            return orig(self, q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kw)
        finally:
            for t, rows in keep:
                t[a_slots] = rows

    monkeypatch.setattr(SparseMqaAttnBackend, "forward_extend", b_without_a)
    h_mut = _wave(env, r_mut, 2, 24)
    assert seen == [cuts[0]]
    assert not torch.equal(h_mut[cuts[0]:], h_ref[cuts[0]:]), "the comparison must see B's attention without A's rows"
    r_seq.close()
    r_mut.close()


def _layer_bufs(pool, layer_id):
    """The K, V and indexer-key buffers of one attention layer of the hybrid K/V pool."""
    return [pool.get_key_buffer(layer_id), pool.get_value_buffer(layer_id), pool.get_index_k_buffer(layer_id)]


# ---------------------------------------------------------------------------------------------------------------------------- the route rows
def test_the_route_rows_of_a_window_are_the_calling_ranges():
    seen = []
    wf = pfo.Wavefront(4, 2)
    a, b = torch.zeros(2, 3), torch.ones(2, 3)

    def rng(mine, tag):
        def run():
            with fw.route_rows_scope(mine):
                wf.switch()                                   # the other range sets ITS rows while this one waits inside its scope
                seen.append((tag, fw.window_route_rows() is mine))
                wf.switch()
            seen.append((tag + "-out", fw.window_route_rows() is None))
            return tag

        return run

    assert wf.run(rng(a, "A"), rng(b, "B")) == ("A", "B")
    assert dict(seen) == {"A": True, "B": True, "A-out": True, "B-out": True}, seen
    assert fw.window_route_rows() is None
