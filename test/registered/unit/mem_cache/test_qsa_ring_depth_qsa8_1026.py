"""qsa8 (1026): the QSA pending index-key ring holds a whole speculative window.

Boot 1026_063048 (Form B, DFlash2 drafter block 8, --speculative-num-draft-tokens 8)
died in the first target verify:

    NotImplementedError: Qwen QSA requires speculative_num_draft_tokens <= the QSA
    compress ratio (4): the pending index-key ring holds one group; got 8

Every row of a decode-like forward stores its pre-compression key into the ring
BEFORE the groups the forward closes are compressed from it. A window [p, p+N)
closes groups whose oldest member is p-ratio+1, so [p-ratio+1, p+N) must sit in
distinct rows: depth >= N + ratio - 1, rounded up to a ratio multiple. The old
one-group ring (depth = ratio) was not enough even for N <= ratio: a 4-token
window starting at p % 4 == 3 overwrote p-3..p-1 with p+1..p+3 before compressing
the group p-3..p.

CPU only; the Triton graph-metadata kernel runs in the Triton interpreter.
"""

import os
import random
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch

from flliper.srt.layers.attention.qsa.metadata import (
    build_group_ring_slots,
    build_pending_ring_slots,
    qsa_ring_depth,
    qsa_ring_depth_for,
)

RATIO = 4


# -- depth arithmetic ---------------------------------------------------------------
@pytest.mark.parametrize(
    "window,depth",
    [(0, 4), (1, 4), (2, 8), (4, 8), (5, 8), (6, 12), (8, 12), (9, 12), (10, 16)],
)
def test_depth_covers_window_plus_one_group(window, depth):
    assert qsa_ring_depth_for(RATIO, window) == depth
    assert depth % RATIO == 0
    assert depth >= max(window, 1) + RATIO - 1


def test_pool_without_the_attribute_reads_as_the_ratio():
    assert qsa_ring_depth(SimpleNamespace(qsa_compress_ratio=4)) == 4
    assert qsa_ring_depth(SimpleNamespace(qsa_compress_ratio=4, qsa_ring_depth=12)) == 12
    assert qsa_ring_depth(None, 4) == 4


# -- a request's verify windows against the ring ------------------------------------
def _run_windows(n_draft: int, depth: int, start_len: int, accepts, num_req_slots: int = 4):
    """Replay a request through verify windows the way the indexer does: store every
    row's key (its position) into its pending slot, then compress each group the
    window closes from the ring. Returns the list of (group_end, members read)."""
    req = 2
    ring = torch.full((num_req_slots * depth,), -1, dtype=torch.long)
    # the prefill's pending tail (positions >= floor_r(len)) went into the ring
    tail = torch.arange((start_len // RATIO) * RATIO, start_len)
    if tail.numel():
        ring[req * depth + tail % depth] = tail
    groups = []
    p = start_len
    for accept in accepts:
        positions = torch.arange(p, p + n_draft)
        rows = torch.arange(n_draft, dtype=torch.int32)
        req_rows = torch.full((n_draft,), req, dtype=torch.int32)
        slots = build_pending_ring_slots(
            token_to_batch_idx=rows,
            req_pool_indices=req_rows,
            sequence_lengths=(positions + 1).to(torch.int32),
            logical_positions=positions,
            compress_ratio=RATIO,
            is_extend=False,
            ring_depth=depth,
        )
        assert slots.unique().numel() == n_draft or depth < n_draft
        ring[slots] = positions
        closing = positions[(positions + 1) % RATIO == 0]
        if closing.numel():
            seq_ids = (closing - p).long()
            locs = build_group_ring_slots(
                req_pool_indices=req_rows,
                group_end_positions=closing,
                sequence_ids=seq_ids,
                compress_ratio=RATIO,
                ring_depth=depth,
            )
            for end, members in zip(closing.tolist(), ring[locs].tolist()):
                groups.append((end, members))
        # rejected rows are rewritten by the next window (same positions)
        p += 1 + accept
    return groups


def _bad(groups):
    return [(e, m) for e, m in groups if m != list(range(e - RATIO + 1, e + 1))]


@pytest.mark.parametrize("n_draft", [1, 2, 3, 4, 5, 6, 7, 8])
def test_every_closed_group_reads_its_own_members(n_draft):
    depth = qsa_ring_depth_for(RATIO, n_draft)
    rng = random.Random(1026 + n_draft)
    for start_len in range(1, 2 * RATIO + 1):
        accepts = [rng.randrange(0, n_draft) for _ in range(40)]
        groups = _run_windows(n_draft, depth, start_len, accepts)
        assert groups, "the replay closed no group"
        assert not _bad(groups), (n_draft, start_len, _bad(groups)[:3])


def test_the_one_group_ring_corrupts_eight_draft_tokens():
    groups = _run_windows(8, RATIO, 5, [7, 0, 3, 5, 1])
    assert _bad(groups)


def test_the_one_group_ring_also_corrupted_four_draft_tokens_mid_window():
    """The latent defect behind the old '<= ratio' bound: p % 4 == 3 closes a group
    on the window's FIRST row and its other members are overwritten by rows 2..4."""
    groups = _run_windows(4, RATIO, 3, [3])
    assert groups[0][0] == 3
    assert groups[0][1] != [0, 1, 2, 3]
    assert not _bad(_run_windows(4, qsa_ring_depth_for(RATIO, 4), 3, [3]))


def test_extend_dump_stays_in_request_slot_zero():
    """Non-pending extend rows dump into rows [0, depth) -- request slot 0, never allocated."""
    depth = 12
    positions = torch.arange(0, 10)
    slots = build_pending_ring_slots(
        token_to_batch_idx=torch.zeros(10, dtype=torch.int32),
        req_pool_indices=torch.tensor([5], dtype=torch.int32),
        sequence_lengths=torch.tensor([10], dtype=torch.int32),
        logical_positions=positions,
        compress_ratio=RATIO,
        is_extend=True,
        ring_depth=depth,
    )
    assert (slots[:8] < depth).all()
    assert slots[8:].tolist() == [5 * depth + 8, 5 * depth + 9]


def test_default_depth_is_byte_identical_to_the_one_group_ring():
    positions = torch.arange(0, 17)
    rows = torch.zeros(17, dtype=torch.int32)
    reqs = torch.tensor([3], dtype=torch.int32)
    kw = dict(
        token_to_batch_idx=rows,
        req_pool_indices=reqs,
        sequence_lengths=torch.tensor([17], dtype=torch.int32),
        logical_positions=positions,
        compress_ratio=RATIO,
        is_extend=False,
    )
    assert torch.equal(build_pending_ring_slots(**kw), 3 * RATIO + positions % RATIO)
    assert torch.equal(build_pending_ring_slots(**kw), build_pending_ring_slots(**kw, ring_depth=RATIO))


# -- the refusal now measures the ring ----------------------------------------------
class _Mode:
    def __init__(self, verify=True, draft_extend=False):
        self._v, self._d = verify, draft_extend

    def is_target_verify(self):
        return self._v

    def is_draft_extend_v2(self):
        return self._d


def _backend(depth):
    from flliper.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend

    b = object.__new__(QwenSparseAttnBackend)
    b.compress_ratio = RATIO
    b.runner = None
    b.token_to_kv_pool = SimpleNamespace(qsa_compress_ratio=RATIO, qsa_ring_depth=depth)
    return b


def test_eight_draft_tokens_pass_on_a_twelve_row_ring():
    _backend(12)._require_chain_speculation(_Mode(), SimpleNamespace(topk=1, draft_token_num=8))


def test_eight_draft_tokens_refuse_on_a_one_group_ring_and_name_the_numbers():
    with pytest.raises(NotImplementedError) as e:
        _backend(4)._require_chain_speculation(_Mode(), SimpleNamespace(topk=1, draft_token_num=8))
    assert "has 4 rows" in str(e.value) and "needs 12" in str(e.value)


def test_draft_extend_window_is_checked_too():
    with pytest.raises(NotImplementedError):
        _backend(4)._require_chain_speculation(
            _Mode(verify=False, draft_extend=True), SimpleNamespace(num_tokens_per_req=4)
        )
    _backend(8)._require_chain_speculation(
        _Mode(verify=False, draft_extend=True), SimpleNamespace(num_tokens_per_req=4)
    )


def test_topk_above_one_still_refuses():
    with pytest.raises(NotImplementedError, match="topk=1"):
        _backend(12)._require_chain_speculation(_Mode(), SimpleNamespace(topk=2, draft_token_num=4))


# -- the server window -> the pool ---------------------------------------------------
@pytest.mark.parametrize(
    "alg,n_draft,steps,depth",
    [
        (None, 8, 7, 4),  # no speculation: one group, whatever stale numbers say
        ("DFLASH", 8, None, 12),  # Form B, DFlash2 block 8
        ("DFLASH", 4, None, 8),
        ("NEXTN", 4, 3, 8),
        ("EAGLE", 2, 5, 12),  # the draft extend window (steps + 1) dominates
    ],
)
def test_mixin_sizes_the_ring_from_the_speculative_window(alg, n_draft, steps, depth):
    from flliper.srt.model_executor.model_runner_kv_cache_mixin import _qsa_ring_depth_for_server

    sa = SimpleNamespace(
        speculative_algorithm=alg,
        speculative_num_draft_tokens=n_draft,
        speculative_num_steps=steps,
    )
    assert _qsa_ring_depth_for_server(sa, RATIO) == depth


def test_mixin_hands_the_depth_to_the_pool():
    import inspect

    from flliper.srt.model_executor import model_runner_kv_cache_mixin as mixin

    src = inspect.getsource(mixin)
    block = src[src.index("_kv_pool_class = QSATokenToKVPool") :][:3000]
    assert "qsa_ring_depth=_qsa_ring_depth_for_server(" in block


def _pool(monkeypatch, depth):
    from flliper.srt.mem_cache import qsa_kv_pool as m

    monkeypatch.setattr(m.HybridLinearKVPool, "__init__", lambda self, **kw: None)
    monkeypatch.setattr(m.QSATokenToKVPool, "get_kv_size_bytes", lambda self: (0, 0))
    return m.QSATokenToKVPool(
        size=256,
        dtype=torch.bfloat16,
        page_size=64,
        head_num=1,
        head_dim=8,
        full_attention_layer_ids=[3, 7],
        device="cpu",
        mamba_pool=None,
        qsa_index_kv_heads=1,
        qsa_index_head_dim=8,
        qsa_compress_ratio=RATIO,
        qsa_token_topk=16,
        num_request_slots=6,
        qsa_index_on_rank=False,
        qsa_ring_depth=depth,
    )


def test_pool_allocates_depth_rows_per_request(monkeypatch):
    pool = _pool(monkeypatch, 12)
    assert pool.qsa_ring_depth == 12
    assert pool.qsa_key_state_buffer_pool[0].shape[0] == 6 * 12
    assert pool.qsa_rope_position_buffer.shape[0] == 6 * 12
    assert _pool(monkeypatch, None).qsa_key_state_buffer_pool[0].shape[0] == 6 * RATIO


@pytest.mark.parametrize("bad", [2, 6, 10])
def test_pool_refuses_a_depth_that_is_no_ratio_multiple(monkeypatch, bad):
    with pytest.raises(ValueError, match="multiple of the compress ratio"):
        _pool(monkeypatch, bad)


# -- P/D tail handoff: the open group's rows ----------------------------------------
def test_tail_ring_slots_default_is_the_old_offsets():
    from flliper.srt.pdflip.tail_handoff import ring_slots

    assert ring_slots(5, 4, 3).tolist() == [20, 21, 22]
    assert ring_slots(5, 4, 3, depth=4, start=8).tolist() == [20, 21, 22]


def test_tail_ring_slots_follow_the_position_on_a_deep_ring():
    from flliper.srt.pdflip.tail_handoff import ring_slots

    # N = 23 -> open group [20, 23); depth 12 -> 20 % 12 = 8
    assert ring_slots(5, 4, 3, depth=12, start=20).tolist() == [68, 69, 70]


def test_tail_ring_payload_crosses_ring_depths_by_position():
    """P (depth 4) reads the open group, D (depth 12) installs it: the payload is
    ordered by position, each side addresses its own ring."""
    from flliper.srt.pdflip.tail_handoff import ring_slots

    n_tokens, ring_rows, req_p, req_d = 23, 3, 2, 4
    start = n_tokens - ring_rows
    p_ring = torch.full((6 * 4,), -1)
    p_ring[ring_slots(req_p, 4, ring_rows, depth=4, start=start)] = torch.arange(start, n_tokens)
    payload = p_ring[ring_slots(req_p, 4, ring_rows, depth=4, start=start)]
    d_ring = torch.full((6 * 12,), -1)
    d_ring[ring_slots(req_d, 4, ring_rows, depth=12, start=start)] = payload
    # D's next decode reads the group ending at 23 from its own ring
    locs = build_group_ring_slots(
        req_pool_indices=torch.tensor([req_d]),
        group_end_positions=torch.tensor([23]),
        sequence_ids=torch.tensor([0]),
        compress_ratio=4,
        ring_depth=12,
    )
    d_ring[req_d * 12 + 23 % 12] = 23
    assert d_ring[locs].tolist() == [[20, 21, 22, 23]]


# -- the CUDA-graph replay kernel (Triton interpreter) -------------------------------
def test_graph_row_metadata_kernel_addresses_the_deep_ring():
    """Subprocess: TRITON_INTERPRET must be set before triton is imported."""
    code = textwrap.dedent(
        """
        import torch
        from flliper.srt.layers.attention.qsa import graph_metadata as g, oob_door
        from flliper.srt.layers.attention.qsa.metadata import (
            build_group_ring_slots, build_pending_ring_slots)
        R, D, FULL, max_pages = 4, 12, 64, 2
        seq = torch.tensor([9, 10, 11, 12, 13, 16, 1], dtype=torch.int32)
        req = torch.tensor([3, 3, 3, 3, 3, 3, 0], dtype=torch.int32)
        rows = seq.numel()
        r2t = torch.arange(8 * 256, dtype=torch.int32).reshape(8, 256)
        out = dict(cl=torch.zeros(rows, dtype=torch.int32), wl=torch.zeros(rows, dtype=torch.int32),
                   pt=torch.zeros(rows, max_pages, dtype=torch.int32), lp=torch.zeros(rows, dtype=torch.int32),
                   ss=torch.zeros(rows, dtype=torch.int64), rl=torch.zeros(rows, R, dtype=torch.int32))
        oob = torch.zeros(oob_door.WORDS, dtype=torch.int64)      # the range checks' counters
        g._qsa_graph_row_metadata_kernel[(rows,)](
            seq, req, out['cl'], out['wl'], out['pt'], out['lp'], out['ss'], out['rl'], r2t, r2t.stride(0),
            max_pages, 10 ** 6, 10 ** 6, oob, RATIO=R, RING_DEPTH=D, FULL_PAGE=FULL, PAGE_BLOCK=128, num_warps=1)
        assert int(oob.abs().sum()) == 0      # nothing out of range
        cur = (seq.long() - 1).clamp_min(0)
        ids = torch.arange(rows, dtype=torch.int32)
        ref_ss = build_pending_ring_slots(token_to_batch_idx=ids, req_pool_indices=req, sequence_lengths=seq,
                                          logical_positions=cur, compress_ratio=R, is_extend=False, ring_depth=D)
        ref_rl = build_group_ring_slots(req_pool_indices=req, group_end_positions=cur, sequence_ids=ids.long(),
                                        compress_ratio=R, ring_depth=D)
        assert torch.equal(out['ss'], ref_ss), (out['ss'], ref_ss)
        assert torch.equal(out['rl'].long(), ref_rl), (out['rl'], ref_rl)
        assert out['ss'][4].item() == 3 * D + 0  # position 12 wraps to row 0 of request 3
        print("GRAPH-OK")
        """
    )
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    if "GRAPH-OK" not in res.stdout and ("interpret" in res.stderr.lower() and "not supported" in res.stderr.lower()):
        pytest.skip("Triton interpreter unavailable: " + res.stderr[-300:])
    assert "GRAPH-OK" in res.stdout, res.stderr[-2000:]
