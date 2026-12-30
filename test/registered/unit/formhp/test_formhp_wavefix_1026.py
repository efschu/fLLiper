"""formhp-wavefix-1026 -- the wavefront cut of a prefill chunk keeps the linear-attention (GDN) track metadata in range.

The formb63 death (boot dkrnfnvfp4bbar1sw310262017, f8e2ad38e): request b215 continued at prefix 21056 with an extend
of 2093 tokens (``#969 EXTENT n=13 reqs=[('b215...', 21056, 23149, 21056, 2093)]``), its last chunk, so the mamba radix track
seqlen was 23149 (unaligned: ``_init_track_ssm_indices`` copies ``h[(23149 - 21056) // 64] = h[32]``, the state after 2048
tokens). The wavefront cut it at m = 2048 (A) | 45 (B); ``build_children`` gave the track to A (boundary 2048 <= m) WITH THE
UNCHANGED seqlen, so A's backend asked for ``h[32]`` of a 2048-token chunk that has 32 intermediate states (0..31): the gather
``ssm_states[dst] = h[src]`` (hybrid_linear_attn_backend._track_mamba_state_extend) hit IndexKernel ``index out of bounds`` and
the next host sync (fla/index.py _prepare_chunk_indices .tolist()) raised the device-side assert. The earlier wavefront rounds
of the boot had B >= 128 rows (boundary > m: B tracks, in range); the first B under one GDN chunk (64) killed the server.

Pinned here with the REAL backend index math (MambaAttnBackendBase._init_track_ssm_indices / _init_track_conv_indices on CPU):
  * the log case: the old cut indexes out of range (IndexError on CPU = the device assert), the new cut tracks A's last state --
    the same absolute ssm and conv position as the unsplit chunk;
  * a sweep over prefixes, cut points and track seqlens (unaligned, the +1-forced mid-step form, aligned at the chunk end):
    every cut either reproduces the unsplit chunk's tracked state exactly or is refused by NAME;
  * the host check (split_violation): cu_seqlens / rows, prefixes and B's initial state, one state slot per request, the track
    -- each violated invariant is a named ``meta:<invariant>`` fallback; a regression of the track rule to the formb63 form is
    caught by the check before any kernel runs;
  * the two-sequence batch of the log (bs=2) is refused by name (batch_size) and never cut.
"""

from __future__ import annotations

import copy
import types

import pytest
import torch

from flliper.srt import formhp_pf_overlap as pfo
from flliper.srt.layers.attention import hybrid_linear_attn_backend as hlab
from flliper.srt.model_executor import forward_batch_info as fbi
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-test-cpu")

CHUNK = 64  # mamba_cache_chunk_size of formb63: max(FLA_CHUNK_SIZE 64, page_size 64)
CONV_LEN = 3  # conv_states_shape[-1] (kernel 4 - 1)
SLOT = 5  # the request's mamba working slot
TRACK_SLOT = 9  # its ping-pong track slot


@pytest.fixture
def chunk_args(monkeypatch):
    def set_chunk(c):
        sa = types.SimpleNamespace(mamba_cache_chunk_size=c, mamba_track_interval=256)
        monkeypatch.setattr(hlab, "get_server_args", lambda: sa)
        monkeypatch.setattr(fbi, "get_server_args", lambda: sa)

    set_chunk(CHUNK)
    return set_chunk


def _fb(T, p, *, seqlen=None, mask=True, bs=1):
    kw = dict(forward_mode=fbi.ForwardMode.EXTEND, batch_size=bs, input_ids=torch.arange(T),
              req_pool_indices=torch.tensor([1] * bs), seq_lens=torch.tensor([p + T]), out_cache_loc=torch.arange(T),
              seq_lens_sum=p + T, seq_lens_cpu=torch.tensor([p + T]), positions=torch.arange(p, p + T), extend_num_tokens=T,
              extend_seq_lens=torch.tensor([T]), extend_prefix_lens=torch.tensor([p]), extend_start_loc=torch.tensor([0]),
              extend_prefix_lens_cpu=[p], extend_seq_lens_cpu=[T])
    if seqlen is not None:
        kw.update(mamba_track_indices=torch.tensor([TRACK_SLOT]), mamba_track_mask=torch.tensor([mask]),
                  mamba_track_seqlens=torch.tensor([seqlen], dtype=torch.int64))
    return fbi.ForwardBatch(**kw)


def _backend_track(fb):
    """The REAL backend index math for one extend batch on CPU: which absolute ssm state position and which absolute conv window
    (token positions) it copies to the track slot. Emulates the kernel's outputs as positions: ``h[k]`` = the state after ``k * chunk`` tokens
    of this chunk (GDN: ``(n - 1) // chunk + 1`` of them), the last_recurrent_state = after ``n``. An out-of-range h index raises
    IndexError exactly where the device gather asserted."""
    stub = types.SimpleNamespace(device=torch.device("cpu"), conv_states_shape=(1, 8, CONV_LEN))
    n = int(fb.extend_seq_lens_cpu[0])
    p = int(fb.extend_prefix_lens_cpu[0])
    h_src, h_dst, f_src, f_dst = hlab.MambaAttnBackendBase._init_track_ssm_indices(stub, torch.tensor([SLOT]), fb)
    chunk = hlab.get_server_args().mamba_cache_chunk_size
    h = torch.arange((n - 1) // chunk + 1) * chunk  # positions of the intermediate states, relative to the chunk
    if h_src.numel():
        assert f_src.numel() == 0 and h_dst.tolist() == [TRACK_SLOT]
        ssm = p + int(h[h_src][0])  # the gather of _track_mamba_state_extend
    else:
        assert f_src.tolist() == [SLOT] and f_dst.tolist() == [TRACK_SLOT]
        ssm = p + n
    qsl = torch.tensor([0, n])  # cu_seqlens of the one-request chunk (query_start_loc)
    conv_idx = hlab.MambaAttnBackendBase._init_track_conv_indices(stub, qsl, fb)
    assert int(conv_idx.min()) >= 0 and int(conv_idx.max()) < n
    return ssm, tuple(p + int(x) for x in conv_idx.reshape(-1))


def _old_cut_a(fb, m):
    """The formb63 cut of the tracked range A: the parent's seqlen unchanged (f8e2ad38e build_children)."""
    a = copy.copy(fb)
    p = int(fb.extend_prefix_lens_cpu[0])
    a.input_ids, a.out_cache_loc, a.positions = fb.input_ids[:m], fb.out_cache_loc[:m], fb.positions[:m]
    a.extend_num_tokens, a.extend_seq_lens_cpu, a.extend_seq_lens = m, [m], torch.tensor([m])
    a.seq_lens, a.seq_lens_cpu, a.seq_lens_sum = torch.tensor([p + m]), torch.tensor([p + m]), p + m
    return a


# ---------------------------------------------------------------------------------------------------------------------
# 1. the log case
# ---------------------------------------------------------------------------------------------------------------------
P_LOG, T_LOG, M_LOG, SEQ_LOG = 21056, 2093, 2048, 23149  # EXTENT n=13 + a_rows(2093) = 1 x 2048 (prefill_sub_chunk_rows)


def test_log_case_unsplit_chunk_tracks_the_state_after_2048_tokens(chunk_args):
    assert _backend_track(_fb(T_LOG, P_LOG, seqlen=SEQ_LOG)) == (P_LOG + 2048, (P_LOG + 2045, P_LOG + 2046, P_LOG + 2047))


def test_log_case_the_old_cut_indexes_h_out_of_range(chunk_args):
    """The crash, on CPU: A (2048 tokens -> 32 intermediate states) with the parent's track seqlen asks for h[32]."""
    a = _old_cut_a(_fb(T_LOG, P_LOG, seqlen=SEQ_LOG), M_LOG)
    with pytest.raises(IndexError):
        _backend_track(a)
    # and the host check names it (the formb63 rule would now be refused, not launched)
    assert pfo.gdn_track_target(SEQ_LOG - P_LOG, M_LOG, CHUNK) is None


def test_log_case_the_new_cut_tracks_as_last_state_of_a(chunk_args):
    fb = _fb(T_LOG, P_LOG, seqlen=SEQ_LOG)
    a, b = pfo.build_children(fb, M_LOG, track_chunk=CHUNK)
    assert b.mamba_track_mask is None and b.mamba_track_indices is None and b.mamba_track_seqlens is None
    assert a.mamba_track_seqlens.tolist() == [P_LOG + M_LOG]  # A's last state: track_ssm_final (last_recurrent_state)
    assert _backend_track(a) == _backend_track(fb) == (P_LOG + 2048, (P_LOG + 2045, P_LOG + 2046, P_LOG + 2047))
    assert fb.mamba_track_seqlens.tolist() == [SEQ_LOG]  # the parent is untouched
    # B: 45 rows at prefix 23104, continues A's state (has_initial_state = extend_prefix_lens > 0, gdn_backend.forward_extend)
    assert b.extend_seq_lens_cpu == [45] and b.extend_prefix_lens_cpu == [P_LOG + M_LOG]
    assert bool((b.extend_prefix_lens > 0).all()) and b.req_pool_indices is fb.req_pool_indices
    assert pfo.split_violation(fb, a, b, M_LOG, track=(SEQ_LOG, CHUNK), track_owner=0,
                               track_seqlens=(P_LOG + M_LOG, SEQ_LOG)) is None


def test_log_case_the_two_sequence_batch_is_never_cut():
    """The chunk with both requests (bd15 1600 + b215 576) fell back by name (batch_size) and ran sequentially."""
    fb = _fb(2176, 16240, bs=2)
    assert pfo.batch_refusal(fb) == "batch_size"
    with pytest.raises(pfo.ForwardBatchSplitRefused, match="batch_size"):
        pfo.build_children(fb, 2048, track_chunk=CHUNK)


# ---------------------------------------------------------------------------------------------------------------------
# 2. the sweep: every cut reproduces the unsplit track or is refused by name
# ---------------------------------------------------------------------------------------------------------------------
def _seqlens(p, T, chunk):
    out = set()
    for t in range(0, T + 1, chunk):
        out.add(p + t + 1)  # the +1-forced mid-step form (_force_track_h / fork / claim anchors)
    for off in range(1, T + 1):
        out.add(p + off)  # every position up to the chunk end (unaligned ones are the default last-chunk form)
    return sorted(out)


@pytest.mark.parametrize("chunk,p,T,m", [
    (4, 0, 13, 8), (4, 8, 13, 8), (4, 12, 16, 8), (4, 4, 9, 8), (4, 4, 11, 4), (4, 0, 24, 16),
    (64, 21056, 2093, 2048), (64, 9600, 2176, 2048), (64, 11776, 2232, 2048), (64, 0, 4100, 2048),
    (4, 0, 13, 6),  # m off the chunk grid
])
def test_every_cut_tracks_the_unsplit_state_or_is_refused_by_name(chunk_args, chunk, p, T, m):
    chunk_args(chunk)
    named = {"track_parent", "track_aligned_mid", "track_grid"}
    seen = {"A": 0, "B": 0, "refused": 0}
    for s in _seqlens(p, T, chunk):
        fb = _fb(T, p, seqlen=s)
        try:
            want = _backend_track(fb)
        except IndexError:
            want = None  # the unsplit chunk itself is out of range (never produced by the scheduler)
        try:
            a, b = pfo.build_children(fb, m, track_chunk=chunk)
        except pfo.ForwardBatchSplitRefused as exc:
            assert str(exc) in named, (s, str(exc))
            seen["refused"] += 1
            continue
        assert want is not None, f"seqlen {s}: the cut accepted a track the unsplit chunk cannot run"
        # (the unsplit kernel's ssm state and conv window end at the same token for every accepted track)
        assert want[1][-1] + 1 == want[0] or want[0] == p, (s, want)
        owners = [c for c in (a, b) if c.mamba_track_mask is not None]
        assert len(owners) == 1, s
        assert _backend_track(owners[0]) == want, (s, owners[0] is a)
        seen["A" if owners[0] is a else "B"] += 1
    if m % chunk == 0:
        # B owns a track only past m: a whole chunk of B (or an aligned chunk end); the log case (B = 45 rows) never
        assert seen["A"] > 0 and (seen["B"] > 0) == (T - m > chunk or (T % chunk == 0 and T > m))
    else:
        assert seen["B"] == 0  # B never owns a track off its chunk grid


def test_mask_off_no_child_tracks(chunk_args):
    fb = _fb(T_LOG, P_LOG, seqlen=-1, mask=False)
    a, b = pfo.build_children(fb, M_LOG, track_chunk=CHUNK)
    assert all(c.mamba_track_mask is None and c.mamba_track_indices is None for c in (a, b))


@pytest.mark.parametrize("seqlen,reason", [
    (P_LOG + 1024, "track_aligned_mid"),  # aligned short of the end: the unsplit kernel copies its last state, conv at 1024
    (P_LOG + T_LOG + 70, "track_parent"),  # h index past the unsplit chunk itself
])
def test_tracks_the_cut_cannot_reproduce_are_named(chunk_args, seqlen, reason):
    with pytest.raises(pfo.ForwardBatchSplitRefused, match=reason) as ei:
        pfo.build_children(_fb(T_LOG, P_LOG, seqlen=seqlen), M_LOG, track_chunk=CHUNK)
    assert f"track_seqlen={seqlen}" in ei.value.detail


# ---------------------------------------------------------------------------------------------------------------------
# 3. the host check (split_violation): named meta:<invariant> fallbacks before any kernel
# ---------------------------------------------------------------------------------------------------------------------
def _cut(T=200, p=64, m=128, seqlen=None):
    fb = _fb(T, p, seqlen=seqlen)
    a, b = pfo.build_children(fb, m, track_chunk=CHUNK if seqlen is not None else None)
    return fb, a, b


def _set_rows(c, n):
    c.input_ids, c.out_cache_loc, c.positions = c.input_ids[:n], c.out_cache_loc[:n], c.positions[:n]


@pytest.mark.parametrize("mutate,inv", [
    (lambda fb, a, b: setattr(b, "extend_seq_lens_cpu", [71]), "rows"),
    (lambda fb, a, b: _set_rows(b, 71), "rows"),
    (lambda fb, a, b: setattr(a, "extend_num_tokens", 127), "rows"),
    (lambda fb, a, b: setattr(b, "extend_prefix_lens_cpu", [64]), "prefix"),  # B would restart at A's prefix
    (lambda fb, a, b: setattr(b, "seq_lens_cpu", torch.tensor([200])), "prefix"),
    (lambda fb, a, b: setattr(a, "seq_lens_sum", 0), "prefix"),
    (lambda fb, a, b: setattr(b, "req_pool_indices", torch.tensor([1])), "slot"),  # an equal value is not the same slot read
    (lambda fb, a, b: setattr(b, "mamba_clear_indices", torch.tensor([1])), "slot"),
    (lambda fb, a, b: setattr(b, "batch_size", 2), "slot"),
])
def test_each_violated_invariant_is_named(mutate, inv):
    fb, a, b = _cut()
    assert pfo.split_violation(fb, a, b, 128) is None
    mutate(fb, a, b)
    bad = pfo.split_violation(fb, a, b, 128)
    assert bad is not None and bad[0] == inv, bad


def test_a_track_on_both_children_or_on_the_wrong_one_is_named(chunk_args):
    s = 64 + 150  # boundary 128 = m: A owns
    fb, a, b = _cut(seqlen=s)
    kw = dict(track=(s, CHUNK), track_owner=0, track_seqlens=(64 + 128, s))
    assert pfo.split_violation(fb, a, b, 128, **kw) is None
    b2 = copy.copy(b)
    b2.mamba_track_mask, b2.mamba_track_indices = a.mamba_track_mask, a.mamba_track_indices
    assert pfo.split_violation(fb, a, b2, 128, **kw)[0] == "track"
    # the formb63 seqlen on A
    assert pfo.split_violation(fb, a, b, 128, **dict(kw, track_seqlens=(s, s)))[0] == "track"
    # no parent track, a child carries one
    assert pfo.split_violation(fb, a, b, 128)[0] == "track"


def test_a_regressed_track_rule_is_caught_before_any_kernel(chunk_args, monkeypatch):
    """The host check does not trust track_plan: put the formb63 rule back (owner A, seqlen unchanged at the boundary == m) and
    build_children refuses with meta:track -- a named sequential chunk instead of the device assert."""
    monkeypatch.setattr(pfo, "track_plan", lambda p, T, m, seqlen, chunk: (0, (seqlen, seqlen)))
    with pytest.raises(pfo.ForwardBatchSplitRefused, match="meta:track") as ei:
        pfo.build_children(_fb(T_LOG, P_LOG, seqlen=SEQ_LOG), M_LOG, track_chunk=CHUNK)
    assert "child=None" in ei.value.detail and f"track_seqlen={SEQ_LOG}" in ei.value.detail


def test_the_fallback_line_carries_reason_and_detail(chunk_args, monkeypatch, caplog):
    monkeypatch.setattr(pfo, "_FALLBACKS", type(pfo._FALLBACKS)())
    try:
        pfo.build_children(_fb(T_LOG, P_LOG, seqlen=P_LOG + 1024), M_LOG, track_chunk=CHUNK)
    except pfo.ForwardBatchSplitRefused as exc:
        with caplog.at_level("WARNING"):
            pfo.fallback(str(exc), getattr(exc, "detail", ""))
    assert any("FORMHP-PFOVERLAP FALLBACK reason=track_aligned_mid count=1 detail=p=21056 T=2093" in r.getMessage()
               for r in caplog.records)
    assert pfo.take_pending_reason() == "track_aligned_mid"
