"""formhp-pfovl-1026 -- a prefill chunk as two token ranges in a wavefront over the layers (formhp_pf_overlap.py).

Runs the REAL protocol modules of the WP11 rig (host runtime, two peer threads with the flag loop, exchange v2 over the fake
fabric, door poller) under a toy causal model whose dense layers carry exactly the state a chunked prefill hands from one chunk
to the next: a recurrent per-layer state (GDN / short conv) and a per-layer KV cache read causally (attention).

Pinned here:
  * the wavefront (A's layer l, B's layer l, A's layer l + 1, ... with A's sub-chunks put before B's dense) gives BIT-IDENTICAL
    outputs to running the two ranges as two sequential chunks AND to the unsplit chunk -- for 2, 3 and 5 sub-chunks (5 makes the
    next window's early puts wait for a slot of B's window: the deferred puts are exercised and counted);
  * the order is load-bearing: the same driver with B's layer before A's (a mutant) gives a different result;
  * the peers are unchanged: host and peers agree on every sequence number (check_flag_agreement), one round per chunk;
  * a window that cannot put A early is joined (exact, named in the line); the instrument line; the driver's own rules
    (strict alternation, an exception in one range re-raised, the other stopped); the forward-batch cut and its refusals.
"""

from __future__ import annotations

import dataclasses
import threading
import types

import pytest
import torch

import formhp_wp11_kit as kit
from flliper.srt import formhp_pf_overlap as pfo
from flliper.srt import formhp_worker_forward as fw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

L, H, E, K = kit.L, kit.H, kit.E, kit.K


# ---------------------------------------------------------------------------------------------------------------------
# rig + toy causal model
# ---------------------------------------------------------------------------------------------------------------------
class FakeColdStream:
    """The host card's cold stream on the rig: the CPU arena's reference partial (stream-all from 0 rows)."""

    runs_on_gpu = True
    stream_all_min = 0

    def __init__(self, rig):
        self.apply = rig.arenas[fw.TIER_CPU].apply
        self.calls = []
        self.stats = {"experts": 0, "bytes": 0}

    def __call__(self, layer, h, slots, w):
        self.calls.append((layer, int(h.shape[0])))
        return fw.reference_masked_partial(self.apply, layer, h, slots, w)

    def take_times(self):
        return {"cold_h2d": 4.0, "cold_wait": 1.0, "cold_compute": 0.5}


@pytest.fixture
def rig_factory():
    import test_formhp_worker_forward_wp11 as wp11

    rigs = []

    def make(**kw):
        r = wp11.Rig(**kw)
        r.host.cold_stream = FakeColdStream(r)
        r.lines = []
        if r.host.prefillclock is not None:
            r.host.prefillclock.emit = lambda line: None
        if r.host.pfpy is not None:
            r.host.pfpy = None
        if r.host.pfovl is not None:
            r.host.pfovl.emit = r.lines.append
        rigs.append(r)
        return r

    yield make
    for r in rigs:
        r.stop.set()
        for t in r.threads:
            t.join(10.0)


@dataclasses.dataclass
class Toy:
    wk: torch.Tensor  # [L, H, H] integer
    wr: torch.Tensor  # [L, H, E] router
    W: object         # the rig's expert weights (shared expert)


def make_toy(rig, seed=7):
    g = torch.Generator().manual_seed(seed)
    return Toy(wk=torch.randint(-1, 2, (L, H, H), generator=g).float(),
               wr=torch.randn(L, H, E, generator=g), W=rig.W)


class ReqState:
    """One request's per-layer state: the recurrent state (GDN-like) and the KV cache (attention-like)."""

    def __init__(self, T):
        self.s = torch.zeros(L, H)
        self.kv = torch.zeros(L, T, H)
        self.reads = []  # (layer, range start) in execution order


def dense(toy, st, layer, x, start):
    """Causal dense part of one layer on rows [start, start + n) of the request: writes the range's KV, reads every KV row up to
    itself (causal), runs the recurrent state over the range in token order. Integer MoE input (exact experts)."""
    n = int(x.shape[0])
    xf = x.float()
    st.reads.append((layer, start))
    st.kv[layer, start : start + n] = xf @ toy.wk[layer]
    cs = torch.cumsum(st.kv[layer, : start + n], dim=0)[start : start + n]
    r = torch.empty(n, H)
    s = st.s[layer].clone()
    for t in range(n):
        s = s * 0.5 + xf[t]
        r[t] = s
    st.s[layer] = s
    return torch.clamp(torch.round(xf + 0.25 * cs + 0.125 * r), -3, 3).to(kit.DT)


def route(toy, layer, h):
    ids = (h.float() @ toy.wr[layer]).topk(K, dim=1).indices
    w = torch.tensor([0.5, 0.25, 0.125][:K]).expand(int(h.shape[0]), K).contiguous()
    return ids, w


def run_range(toy, st, x, start, moe):
    for layer in range(L):
        h = dense(toy, st, layer, x, start)
        ids, w = route(toy, layer, h)
        out = moe(layer, h, ids, w)
        x = torch.clamp(torch.round(h.float() + out.float() / 64.0), -3, 3).to(kit.DT)
    return x


def tokens(T, seed=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-3, 4, (T, H), generator=g).float().to(kit.DT)


def sequential(rig, toy, x, cuts):
    """The chunk as consecutive sequential chunks (``cuts`` = their starts), one round per chunk."""
    st = ReqState(int(x.shape[0]))
    outs = []
    bounds = list(cuts) + [int(x.shape[0])]
    for a, b in zip(bounds[:-1], bounds[1:]):
        outs.append(run_range(toy, st, x[a:b], a, lambda l, h, i, w: rig.host.moe_forward(
            l, h, i, w, shared_out=kit.shared_out(toy.W, h))))
    return torch.cat(outs), st


def wavefront(rig, toy, x, m, *, swap=False):
    T = int(x.shape[0])
    st = ReqState(T)
    wf = pfo.Wavefront(T, m)

    def moe(layer, h, ids, w):
        wf_, child = pfo.current()
        return rig.host.moe_forward_wavefront(wf_, child, layer, h, ids, w, kit.shared_out(toy.W, h))

    def fa():
        return run_range(toy, st, x[:m], 0, moe)

    def fb():
        return run_range(toy, st, x[m:], m, moe)

    if swap:  # mutant: B's dense of layer l before A's (the order a broken driver would produce)
        def fa():  # noqa: F811
            return _swapped(toy, st, x, m, rig, wf)

        ya, yb = wf.run(fa, lambda: None)
        return ya, st
    ya, yb = wf.run(fa, fb)
    return torch.cat([ya, yb]), st


def _swapped(toy, st, x, m, rig, wf):
    """B's dense before A's in every layer, the windows sequential (no peer protocol change): only the dense order differs."""
    xa, xb = x[:m], x[m:]
    for layer in range(L):
        hb = dense(toy, st, layer, xb, m)
        ha = dense(toy, st, layer, xa, 0)
        h = torch.cat([ha, hb])
        ids, w = route(toy, layer, h)
        out = rig.host.moe_forward(layer, h, ids, w, shared_out=kit.shared_out(toy.W, h))
        y = torch.clamp(torch.round(h.float() + out.float() / 64.0), -3, 3).to(kit.DT)
        xa, xb = y[:m], y[m:]
    return torch.cat([xa, xb])


# ---------------------------------------------------------------------------------------------------------------------
# 1. exactness on the real protocol
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("T", [16, 21, 40])
def test_wavefront_is_bit_identical_to_sequential_chunks_and_to_the_unsplit_chunk(rig_factory, T):
    r_seq, r_one, r_wf = rig_factory(), rig_factory(), rig_factory()
    toy = make_toy(r_seq)
    x = tokens(T)
    m = r_wf.host.a_rows(T)
    assert m > 0 and m % kit.geometry().prefill_sub_chunk_rows == 0 and m < T
    assert r_wf.host.split_refusal(T) is None
    y_seq, _ = sequential(r_seq, toy, x, [0, m])
    y_one, _ = sequential(r_one, toy, x, [0])
    with fw.CollectiveTrace(forbid=True).active() as trace:
        y_wf, st = wavefront(r_wf, toy, x, m)
    assert trace.ops == []
    assert torch.equal(y_wf, y_seq) and torch.equal(y_wf, y_one)
    # the dense order the wavefront ran: per layer A then B, A of layer l + 1 after B of layer l started
    assert st.reads == [(l, s) for l in range(L) for s in (0, m)]
    for r in (r_seq, r_one, r_wf):
        r.close()
    # one round on the protocol for the wavefront chunk, host and peers agree on every sequence number
    fw.check_flag_agreement(r_wf.traces[0], {kit.P1: r_wf.traces[kit.P1], kit.P2: r_wf.traces[kit.P2]}, L)
    assert r_wf.host.round_no == 1 and r_seq.host.round_no == 2
    lines = [ln for ln in r_wf.lines if "mode=wavefront" in ln]
    assert len(lines) == 1, r_wf.lines
    ln = lines[0]
    assert f" tokens={T} a_rows={m} b_rows={T - m} windows={L} split={L} joined=0 " in ln
    assert "h2d_ms=4.0 h2d_hidden_ms=3.0 h2d_exposed_ms=1.0" in ln
    if T == 40:  # 5 sub-chunks: A(l+1)'s slots were still held by B(l)'s chunks -> put from B's collect loop
        assert " deferred_puts=0 " not in ln
    if T == 16:  # 2 sub-chunks: A uses slot 0, B slot 1 -> A(l+1) goes out at once, nothing deferred
        assert " deferred_puts=0 " in ln
    seq_lines = [ln for ln in r_seq.lines if "mode=sequential" in ln]
    assert len(seq_lines) == 2 and all(" split=0 " in s for s in seq_lines)


def test_the_dense_order_is_load_bearing(rig_factory):
    """Mutant: B's attention/state read before A wrote it -> a different result (the test above is not vacuous)."""
    r_seq, r_mut = rig_factory(), rig_factory()
    toy = make_toy(r_seq)
    x = tokens(21)
    m = r_seq.host.a_rows(21)
    y_seq, _ = sequential(r_seq, toy, x, [0, m])
    y_mut, _ = wavefront(r_mut, toy, x, m, swap=True)
    assert not torch.equal(y_mut, y_seq)
    r_seq.close()
    r_mut.close()


def test_a_window_that_cannot_go_early_is_joined_exactly_and_named(rig_factory):
    r_seq, r_wf = rig_factory(), rig_factory()
    toy = make_toy(r_seq)
    x = tokens(21)
    m = r_wf.host.a_rows(21)
    r_wf.host.cold_stream.stream_all_min = 10_000  # a routed window: its owners need B's router -> joined
    assert r_wf.host.split_refusal(21) == "routed_window"
    y_seq, _ = sequential(r_seq, toy, x, [0, m])
    y_wf, _ = wavefront(r_wf, toy, x, m)
    assert torch.equal(y_wf, y_seq)
    r_seq.close()
    r_wf.close()
    ln = [ln for ln in r_wf.lines if "mode=wavefront" in ln][0]
    assert f" split=0 joined={L} " in ln and f"join=routed_window:{L}" in ln


def test_back_to_back_wavefront_and_sequential_rounds_share_one_exchange(rig_factory):
    r_ref, r = rig_factory(), rig_factory()
    toy = make_toy(r)
    for T, seed in ((21, 3), (5, 4), (40, 5)):
        x = tokens(T, seed)
        m = r.host.a_rows(T)
        y_ref, _ = sequential(r_ref, toy, x, [0])
        if T > 8 and m:
            y, _ = wavefront(r, toy, x, m)
        else:
            y, _ = sequential(r, toy, x, [0])
        assert torch.equal(y, y_ref), T
    r_ref.close()
    r.close()
    fw.check_flag_agreement(r.traces[0], {kit.P1: r.traces[kit.P1], kit.P2: r.traces[kit.P2]}, L)


# ---------------------------------------------------------------------------------------------------------------------
# 2. the driver
# ---------------------------------------------------------------------------------------------------------------------
def test_the_wavefront_alternates_strictly_and_carries_results():
    log = []
    wf = pfo.Wavefront(4, 2)

    def child(tag, n):
        def fn():
            for i in range(n):
                log.append((tag, i, threading.current_thread().name))
                wf.switch()
            return tag
        return fn

    a, b = wf.run(child("A", 3), child("B", 2))
    assert (a, b) == ("A", "B")
    assert [(t, i) for t, i, _ in log] == [("A", 0), ("B", 0), ("A", 1), ("B", 1), ("A", 2)]
    # formhp-cublaswf-1028 / formhp-vramdiff-1028: range A runs on the CALLER (its cuBLAS handle + workspace exist), range B on a
    # PERSISTENT pool child (formhp-pfovl-w<n>)
    names = [n for _, _, n in log]
    assert {n for (t, _, n) in zip([x[0] for x in log], range(len(log)), names) if t == "A"} == {threading.current_thread().name}
    b = {n for (t, _i, n) in log if t == "B"}
    if wf._green:  # formhp-greenwf-1101 (default): range B is a greenlet on the caller's thread too
        assert b == {threading.current_thread().name}
    else:
        assert len(b) == 1 and next(iter(b)).startswith("formhp-pfovl-w")
    assert pfo.current() is None


def test_an_exception_in_one_range_is_reraised_and_stops_the_other():
    wf = pfo.Wavefront(4, 2)
    seen = []

    def fa():
        wf.switch()
        raise ValueError("range A broke")

    def fb():
        wf.switch()
        seen.append("B resumed")
        wf.switch()
        seen.append("never")

    with pytest.raises(ValueError, match="range A broke"):
        wf.run(fa, fb)
    assert "never" not in seen


def test_switch_outside_a_child_is_refused():
    wf = pfo.Wavefront(4, 2)
    with pytest.raises(RuntimeError, match="outside"):
        wf.switch()


def test_children_carry_the_callers_context_variables_each_in_its_own_copy():
    import contextvars

    var = contextvars.ContextVar("pfovl_test", default="unset")
    var.set("caller")
    wf = pfo.Wavefront(4, 2)
    seen = []

    def fa():
        seen.append(("A", var.get()))
        var.set("A-only")
        wf.switch()
        seen.append(("A", var.get()))

    def fb():
        seen.append(("B", var.get()))

    wf.run(fa, fb)
    assert seen == [("A", "caller"), ("B", "caller"), ("A", "A-only")]
    assert var.get() == "caller"


def test_a_chunks_rule():
    assert pfo.a_chunks(2, 2) == 1 and pfo.a_chunks(3, 2) == 1 and pfo.a_chunks(6, 2) == 2 and pfo.a_chunks(1, 2) == 0


# ---------------------------------------------------------------------------------------------------------------------
# 3. the forward-batch cut
# ---------------------------------------------------------------------------------------------------------------------
def _fb(T=10, p=4, **kw):
    from flliper.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    base = dict(forward_mode=ForwardMode.EXTEND, batch_size=1, input_ids=torch.arange(T), req_pool_indices=torch.tensor([3]),
                seq_lens=torch.tensor([p + T]), out_cache_loc=torch.arange(100, 100 + T), seq_lens_sum=p + T,
                seq_lens_cpu=torch.tensor([p + T]), positions=torch.arange(p, p + T), extend_num_tokens=T,
                extend_seq_lens=torch.tensor([T]), extend_prefix_lens=torch.tensor([p]), extend_start_loc=torch.tensor([0]),
                extend_prefix_lens_cpu=[p], extend_seq_lens_cpu=[T])
    base.update(kw)
    return ForwardBatch(**base)


def test_the_cut_is_two_consecutive_chunked_prefill_batches():
    fb = _fb(T=10, p=4)
    a, b = pfo.build_children(fb, 6)
    assert a.input_ids.tolist() == list(range(6)) and b.input_ids.tolist() == list(range(6, 10))
    assert a.positions.tolist() == list(range(4, 10)) and b.positions.tolist() == list(range(10, 14))
    assert a.out_cache_loc.tolist() == list(range(100, 106)) and b.out_cache_loc.tolist() == list(range(106, 110))
    assert (a.extend_prefix_lens_cpu, a.extend_seq_lens_cpu, a.seq_lens_cpu.tolist(), a.seq_lens_sum) == ([4], [6], [10], 10)
    assert (b.extend_prefix_lens_cpu, b.extend_seq_lens_cpu, b.seq_lens_cpu.tolist(), b.seq_lens_sum) == ([10], [4], [14], 14)
    assert b.extend_prefix_lens.tolist() == [10] and b.extend_seq_lens.tolist() == [4] and b.extend_start_loc.tolist() == [0]
    assert a.req_pool_indices is fb.req_pool_indices and b.req_pool_indices is fb.req_pool_indices
    assert fb.input_ids.tolist() == list(range(10))  # the parent is untouched


@pytest.mark.parametrize("seqlen,owner,child_seqlen", [(9, 0, 9), (11, 0, 10), (13, 1, 13), (14, 1, 14)])
def test_the_mamba_track_goes_to_the_range_that_holds_the_boundary(seqlen, owner, child_seqlen):
    """GDN track rule (_init_track_ssm_indices, chunk 2): unaligned seqlen -> h at the boundary floor, aligned at the chunk end ->
    the last state. formhp-wavefix-1026: a boundary exactly at m is A's LAST state, so A gets seqlen p + m (the unchanged seqlen
    indexed h[m / chunk] of an A with m / chunk states: the formb63 device assert); test_formhp_wavefix_1026.py has the sweep."""
    fb = _fb(T=10, p=4, mamba_track_indices=torch.tensor([7]), mamba_track_mask=torch.tensor([True]),
             mamba_track_seqlens=torch.tensor([seqlen]))
    kids = pfo.build_children(fb, 6, track_chunk=2)
    assert kids[owner].mamba_track_indices is not None and kids[1 - owner].mamba_track_indices is None
    c = kids[owner]
    assert c.mamba_track_seqlens.tolist() == [child_seqlen]
    # the owner's own kernel copies the parent's tracked state: same absolute position, h index in range
    p, pc, n = 4, c.extend_prefix_lens_cpu[0], c.extend_seq_lens_cpu[0]
    want = pfo.gdn_track_target(seqlen - p, 10, 2)
    got = pfo.gdn_track_target(child_seqlen - pc, n, 2)
    assert got is not None and (p + want[1], p + want[2]) == (pc + got[1], pc + got[2])


def test_an_aligned_track_short_of_the_chunk_end_is_refused_by_name():
    fb = _fb(T=10, p=4, mamba_track_indices=torch.tensor([7]), mamba_track_mask=torch.tensor([True]),
             mamba_track_seqlens=torch.tensor([10]))
    with pytest.raises(pfo.ForwardBatchSplitRefused, match="track_aligned_mid"):
        pfo.build_children(fb, 6, track_chunk=2)


@pytest.mark.parametrize("kw,reason", [
    (dict(batch_size=2), "batch_size"),
    (dict(return_logprob=True), "logprob"),
    (dict(input_embeds=torch.zeros(10, 4)), "field:input_embeds"),
    (dict(token_type_ids=torch.zeros(10)), "field:token_type_ids"),
])
def test_a_batch_it_cannot_cut_is_refused_by_name(monkeypatch, kw, reason):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_LOGPROB", "0")                  # on, a pass that is asked for probabilities is cut like every other: test_formhp_pf_overlap_logprob_1225
    assert pfo.batch_refusal(_fb(**kw)) == reason
    with pytest.raises(pfo.ForwardBatchSplitRefused, match=reason):
        pfo.build_children(_fb(**kw), 6)


def test_the_cut_slices_the_mrope_positions_on_the_token_axis():
    """formb59: the VL model sets M-RoPE positions [3, T] on every text chunk; they were refused (field:mrope_positions) and no
    7424-token chunk ever split."""
    mr = torch.arange(30).reshape(3, 10)
    fb = _fb(T=10, p=4, mrope_positions=mr, positions=mr.clone())
    assert pfo.batch_refusal(fb) is None
    a, b = pfo.build_children(fb, 6)
    assert torch.equal(a.mrope_positions, mr[:, :6]) and torch.equal(b.mrope_positions, mr[:, 6:])
    assert torch.equal(a.positions, mr[:, :6]) and torch.equal(b.positions, mr[:, 6:])
    with pytest.raises(pfo.ForwardBatchSplitRefused, match="token_fields"):
        pfo.build_children(_fb(T=10, p=4, mrope_positions=torch.zeros(3, 9)), 6)


def test_the_mode_must_be_a_plain_extend():
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    assert pfo.batch_refusal(_fb(forward_mode=ForwardMode.MIXED)).startswith("mode:")


def test_fallbacks_are_named_once_then_sampled(caplog):
    with caplog.at_level("WARNING"):
        for _ in range(3):
            pfo.fallback("test_reason_pfovl", "x")
    msgs = [r.getMessage() for r in caplog.records if "test_reason_pfovl" in r.getMessage()]
    assert len(msgs) == 1 and "FORMHP-PFOVERLAP FALLBACK reason=test_reason_pfovl count=1" in msgs[0]
    assert pfo.fallback_counts()["test_reason_pfovl"] == 3


def test_the_switch_is_default_on(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP", raising=False)
    assert pfo.enabled() is True
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP", "0")
    assert pfo.enabled() is False


def test_without_the_instrument_the_wavefront_is_unchanged(rig_factory):
    """The open range-A state is closed by the window itself, not by the instrument (no double put with the clock off)."""
    r_seq, r_wf = rig_factory(), rig_factory()
    r_wf.host.pfovl = None
    r_wf.host.prefillclock = None
    toy = make_toy(r_seq)
    x = tokens(40)
    m = r_wf.host.a_rows(40)
    y_seq, _ = sequential(r_seq, toy, x, [0, m])
    y_wf, _ = wavefront(r_wf, toy, x, m)
    assert torch.equal(y_wf, y_seq)
    r_seq.close()
    r_wf.close()
    fw.check_flag_agreement(r_wf.traces[0], {kit.P1: r_wf.traces[kit.P1], kit.P2: r_wf.traces[kit.P2]}, L)
    puts = [e for e in r_wf.traces[0].events if e.kind == "put_request"]
    assert len(puts) == len({(e.round_no, e.layer, e.chunk, e.peer) for e in puts})  # every chunk put exactly once per peer


# ---------------------------------------------------------------------------------------------------------------------
# 4. the PLE cut (qwen4_exp): the parent's PLE batch cut at m == the PLE batches of the two chunks
# ---------------------------------------------------------------------------------------------------------------------
class _Pool:
    def __init__(self, hist):
        self.hist = hist
        self.ple_window_cache = None

    def get_mamba_indices(self, rpi):
        return torch.full_like(rpi, 5)

    def get_ngram_context(self, idx):
        return self.hist.clone()


def test_the_ple_cut_equals_the_ple_batches_of_two_consecutive_chunks(monkeypatch):
    import flliper.srt.models.qwen4_exp as q
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

    monkeypatch.setattr(q._ple_handoff, "enabled", lambda: False)
    T, p, m, n = 10, 4, 6, 3
    g = torch.Generator().manual_seed(11)
    toks = torch.randint(1, 50, (T,), generator=g)
    h0 = torch.tensor([[7, 9]])
    pool = _Pool(h0)
    backend = types.SimpleNamespace(req_to_token_pool=pool, token_to_kv_pool=None)
    fb = _fb(T=T, p=p, input_ids=toks)
    with forward_context(ForwardContext(attn_backend=backend)):
        parent = q._prepare_ple_batch(toks, fb, ngram_size=n, ngram_eos_token_id=0)
        cut_a, cut_b = q._split_ple_batch_for_wavefront(parent, m)
        fa, fbb = pfo.build_children(fb, m)
        ref_a = q._prepare_ple_batch(fa.input_ids, fa, ngram_size=n, ngram_eos_token_id=0)
        pool.hist = torch.cat([h0, toks[:m].unsqueeze(0)], dim=1)[:, -(n - 1):]  # A's commit: the history B's chunk reads
        ref_b = q._prepare_ple_batch(fbb.input_ids, fbb, ngram_size=n, ngram_eos_token_id=0)
    for cut, ref in ((cut_a, ref_a), (cut_b, ref_b)):
        for f in ("lengths", "req_indices", "token_offsets", "valid_tokens", "state_indices", "ngram_context"):
            assert torch.equal(getattr(cut, f), getattr(ref, f)), f
        for f in ("row_width", "physical_tokens", "processed_tokens", "use_decode_fast_path", "ngram_eos_token_id", "mode"):
            assert getattr(cut, f) == getattr(ref, f), f
    # the n-gram windows of every token are the parent's (the hash input the PLE embedding reads)
    win = lambda b: b.ngram_context.unfold(1, n, 1)[b.req_indices, b.token_offsets]  # noqa: E731
    assert torch.equal(torch.cat([win(cut_a), win(cut_b)]), win(parent))
    with pytest.raises(pfo.ForwardBatchSplitRefused, match="ple_layout"):
        q._split_ple_batch_for_wavefront(parent, T)


# ---------------------------------------------------------------------------------------------------------------------
# 5. the model glue (Qwen4ExpModel._formhp_wavefront_layers) through the real host hook (formhp_host_mlp)
# ---------------------------------------------------------------------------------------------------------------------
class _Backend:
    def __init__(self, name, pool):
        self.name = name
        self.req_to_token_pool = pool
        self.token_to_kv_pool = None
        self.inited = []

    def init_forward_metadata(self, fb):
        self.inited.append((fb.extend_prefix_lens_cpu[0], fb.extend_seq_lens_cpu[0]))


def _glue_model(toy, st, seen):
    from flliper.srt.model_executor.forward_context import get_attn_backend

    class Mlp:
        def __init__(self, layer):
            self.layer = layer
            self.experts = types.SimpleNamespace()

    mlps = [Mlp(i) for i in range(L)]

    def loop(hs, residual, pos, fb, ple, aux, dflash, ple_prefetch=True):
        seen.append((get_attn_backend().name, fb.extend_prefix_lens_cpu[0], int(pos[..., 0].reshape(-1)[0]), ple_prefetch))
        if pos.dim() == 2:
            assert pos.shape == (3, int(hs.shape[0])) and torch.equal(fb.mrope_positions, pos)
        start = fb.extend_prefix_lens_cpu[0] - 4
        x = hs
        for layer in range(L):
            h = dense(toy, st, layer, x, start)
            out = fw.formhp_host_mlp(mlps[layer], h, fb, layer)
            x = torch.clamp(torch.round(h.float() + out.float() / 64.0), -3, 3).to(kit.DT)
            if layer in dflash:
                aux.append(x.float()[:, :2] * (layer + 1))
        return x, None

    layer_obj = types.SimpleNamespace(is_nextn=False, _is_layer_to_capture=False)
    return types.SimpleNamespace(layers=[layer_obj] * L, start_layer=0, end_layer=L, _qwen4_layer_loop=loop,
                                 pp_group=types.SimpleNamespace(is_first_rank=True, is_last_rank=True))


# formhp-pfpipe-1027: two ranges and K = 3 (hard); formhp-pfhost-1028 F2: the rule (0) runs 2 ranges until measured rounds say more pay
@pytest.mark.parametrize("ranges", ["2", "3", "0"])
def test_the_model_glue_runs_two_child_batches_with_their_own_backends_and_matches_the_sequential_loop(rig_factory, monkeypatch,
                                                                                                      ranges):
    import flliper.srt.models.qwen4_exp as q

    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", ranges)
    pfo.reset_range_policy(probe_every=0)
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

    r_seq, r_wf = rig_factory(), rig_factory()
    toy = make_toy(r_seq)
    T, p = 40, 4
    x = tokens(T)
    for r in (r_seq, r_wf):
        r.host.route_fn = lambda mlp, h, fb: route(toy, mlp.layer, h)
        r.host.shared_fn = lambda mlp, h: kit.shared_out(toy.W, h)
    parent_backend = _Backend("parent", _Pool(None))
    pos = torch.arange(p, p + T).expand(3, T).contiguous()  # M-RoPE positions [3, T], as the VL model passes them (formb59)
    fb = _fb(T=T, p=p, mrope_positions=pos)
    kids = []

    def factory():
        kids.append(_Backend(f"child{len(kids)}", parent_backend.req_to_token_pool))
        return kids[-1]

    pfo.set_backend_factory(factory)
    try:
        # the sequential reference: the same loop, no wavefront (the hook goes to moe_forward)
        fw.install_formhp_host_runtime(r_seq.host)
        seen_seq, st_seq = [], ReqState(T)
        model = _glue_model(toy, st_seq, seen_seq)
        aux_ref = []
        with forward_context(ForwardContext(attn_backend=parent_backend)):
            y_ref, _ = model._qwen4_layer_loop(x, None, pos, fb, None, aux_ref, (1, 3))
        fw.clear_formhp_runtimes()
        fw.install_formhp_host_runtime(r_wf.host)
        seen, st = [], ReqState(T)
        model = _glue_model(toy, st, seen)
        with forward_context(ForwardContext(attn_backend=parent_backend)):
            got = q.Qwen4ExpModel._formhp_wavefront_layers(model, x, pos, fb, None, (1, 3))
        assert got is not None
        y, aux = got
        assert torch.equal(y, y_ref)
        assert len(aux) == 2 and all(torch.equal(a, b) for a, b in zip(aux, aux_ref))
        bounds = [0] + r_wf.host.range_cuts(T) + [T]
        assert len(bounds) - 1 == {"2": 2, "3": 3, "0": 2}[ranges]
        # each range saw ITS backend (the forward context of its own thread) and its own chunk, without the PLE prefetch
        assert sorted(seen) == sorted([(f"child{i}", p + a, p + a, False) for i, a in enumerate(bounds[:-1])])
        for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            assert kids[i].inited == [(p + a, b - a)]
        assert parent_backend.inited == []
    finally:
        fw.clear_formhp_runtimes()
        pfo.set_backend_factory(None)
        r_seq.close()
        r_wf.close()
    ln = [ln for ln in r_wf.lines if "mode=wavefront" in ln]
    assert len(ln) == 1 and f" split={L} joined=0 " in ln[0]


def test_the_model_glue_falls_back_by_name_without_a_backend_factory(rig_factory, caplog):
    import flliper.srt.models.qwen4_exp as q
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

    r = rig_factory()
    toy = make_toy(r)
    pfo.set_backend_factory(None)
    fw.install_formhp_host_runtime(r.host)
    try:
        model = _glue_model(toy, ReqState(40), [])
        with caplog.at_level("WARNING"), forward_context(ForwardContext(attn_backend=_Backend("p", _Pool(None)))):
            got = q.Qwen4ExpModel._formhp_wavefront_layers(model, tokens(40), torch.arange(4, 44), _fb(T=40, p=4), None, ())
        assert got is None
        assert pfo.fallback_counts().get("no_backend_factory", 0) >= 1
        # the chunk then runs sequentially; its round line names the reason (every round, not sampled)
        sequential(r, toy, tokens(40), [0])
    finally:
        fw.clear_formhp_runtimes()
        r.close()
    ln = [ln for ln in r.lines if "mode=sequential" in ln]
    assert len(ln) == 1 and " reason=no_backend_factory " in ln[0], r.lines


# ---------------------------------------------------------------------------------------------------------------------
# 6. coexistence with formhp-pfbal R1 (the 5090 pulls the 3080s' partials over BAR1), R2 (eager per-peer puts), R3 (capped ring)
# ---------------------------------------------------------------------------------------------------------------------
def _pull_mode(rig):
    for ex in rig.ex.values():  # the fabric reads like the aperture (as test_formhp_pfp2p_1026)
        tr = ex.transport

        def get(src, offset, out, stream=None, tr=tr):
            flat = out.view(torch.uint8).reshape(-1)
            flat.copy_(tr.fabric.windows[src][offset: offset + flat.numel()])

        tr.get = get
        ex.pull = True
    pumps = []
    rig.host.cold_stream.pump = lambda capped: pumps.append(bool(capped))
    return pumps


@pytest.mark.parametrize("T", [21, 40, 56])
def test_wavefront_in_pull_mode_with_eager_puts_and_the_capped_ring_stays_exact(rig_factory, T):
    r_seq, r_wf = rig_factory(), rig_factory()
    _pull_mode(r_seq)
    pumps = _pull_mode(r_wf)
    assert r_wf.host.eager_puts_on and r_wf.geo.pull_depth >= 1
    toy = make_toy(r_seq)
    x = tokens(T)
    m = r_wf.host.a_rows(T)
    y_seq, _ = sequential(r_seq, toy, x, [0, m])
    y_wf, _ = wavefront(r_wf, toy, x, m)
    assert torch.equal(y_wf, y_seq)
    r_seq.close()
    r_wf.close()
    fw.check_flag_agreement(r_wf.traces[0], {kit.P1: r_wf.traces[kit.P1], kit.P2: r_wf.traces[kit.P2]}, L)
    n = -(-T // kit.geometry().prefill_sub_chunk_rows)
    assert r_wf.ex[0].stats["pulls"] == 2 * n * L  # every prefill partial of both 3080s was READ out of their regions
    puts = [e for e in r_wf.traces[0].events if e.kind == "put_request"]
    assert len(puts) == len({(e.round_no, e.layer, e.chunk, e.peer) for e in puts}) == 2 * n * L
    assert False in pumps  # the window end filled the ring deep after every window (R3)
    ln = [ln for ln in r_wf.lines if "mode=wavefront" in ln][0]
    assert f" split={L} joined=0 " in ln


def test_the_wavefront_feeds_the_balancers_dense_overlap(rig_factory):
    r = rig_factory()
    bal = types.SimpleNamespace(dense_overlap=0.0)
    seen = []

    class FakePeerCold:  # the board's split: host takes every cold row (the rig has no peer cold executors)
        stream_all_min = 0

        def __init__(self):
            self.bal = bal
            self.share = types.SimpleNamespace(fail=None)

        def assign(self, layer, seq, cpu_slots, arena, T, *, stream, n_cold):
            seen.append(bal.dense_overlap)
            return None

        def failures(self, layer, seq):
            return []

        def take_round(self):
            return None

    r.host.peer_cold = FakePeerCold()
    toy = make_toy(r)
    x = tokens(40)
    m = r.host.a_rows(40)
    wavefront(r, toy, x, m)
    sequential(r, toy, tokens(40, 9), [0])
    r.close()
    assert seen[:L] == [m / 40.0] * L  # A opened every window of the wavefront round: dense_overlap = m / T
    assert seen[L:] == [0.0] * L       # a sequential round: back to the configured value


@pytest.mark.parametrize("pull,n,last,k,free", [
    (False, 6, 3, 0, False), (False, 6, 4, 0, True),   # request/partial slot 0 last held by chunk 4
    (True, 6, 4, 0, False), (True, 6, 5, 0, True),     # R1 out-slot 0 (pull depth 5) last held by chunk 5: stricter
    (True, 8, 6, 0, True), (True, 8, 6, 1, False),     # n=8: slot 1 last chunk 7
    (True, 3, 0, 1, False), (True, 3, 1, 1, True),
])
def test_the_next_windows_chunk_waits_for_every_reuse_of_its_slots(pull, n, last, k, free):
    geo = types.SimpleNamespace(buffer_depth=2, pull_depth=5)
    rt = types.SimpleNamespace(exchange=types.SimpleNamespace(geometry=geo, pull=pull), _pfo_coll=(0, 3, n, last))
    assert fw.FormhpHostRuntime._pfo_slot_free(rt, k) is free
    rt._pfo_coll = None
    assert fw.FormhpHostRuntime._pfo_slot_free(rt, k) is True
