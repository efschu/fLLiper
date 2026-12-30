# SPDX-License-Identifier: Apache-2.0
"""formhp-pfgap-1110: the wavefront of a multi-request chunk whose FIRST request is too short for a cut.

Boot ``boot_weg2_dkrnfnvfp4bbar1sw311100910_d15fc67a69_1110_091052.D.log`` (7xc5b), TP0: of the 27 chunks >= 4096 rows five ran
``FORMHP-PFOVERLAP mode=sequential reason=multi_first_short`` (22 ran ``mode=wavefront``), each the head of short request(s) + a
long chunked one (``FORMHP-PFGAP rid_rows=771b674a:131,b005a462:25,8d303263:16128`` / ``618e0c7f:1209,69439c8c:168,60db0999:14976``
/ ``53b1e691:821,8f812ce3:15552``): wall 4332-4641 ms at 16.3k rows against 3263-3656 ms of the wavefront chunks of 13.5-16.3k rows,
other_between_card_ms p50 1665 against 808. ``multi_cuts`` only cuts inside the FIRST request. A cut inside a later request is
refused by the mamba track grid (``(cut - offset_of_request) % 64``, the offset 156 of the long request is no multiple of 64) --
so the longest request moves to the front (``rotate_requests``), the usual cut runs inside it, the output rows go back.

CPU only, one file, plain pytest, never -n."""

from __future__ import annotations

import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_latte_1029 import _fb_multi, _ple_parent, _windows  # noqa: E402,F401

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

LENS = (131, 25, 16128)  # 7xc5b round 3357: rid_rows=771b674a:131,b005a462:25,8d303263:16128
PRES = (0, 0, 21000)
T = sum(LENS)


@pytest.fixture
def pfo():
    from flliper.srt import formhp_pf_overlap as m

    return m


@pytest.fixture(autouse=True)
def _switch(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_MULTI_FRONT", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_MULTI", raising=False)


def _fb(lens=LENS, pres=PRES, **kw):
    return _fb_multi(lens=lens, pres=pres, **kw)


# ---------------------------------------------------------------------------------------------------------------------------
# 1. which request goes to the front, and when
# ---------------------------------------------------------------------------------------------------------------------------
def test_the_longest_request_is_the_front_one(pfo):
    assert pfo.multi_front(_fb()) == 2
    assert pfo.multi_front(_fb((3941, 256), (192, 0))) == 0  # the first is the longest: nothing to rotate
    assert pfo.multi_front(_fb((2000, 2000, 500), (0, 0, 0))) == 0  # equal lengths: the first
    assert pfo.multi_front(_fb((500, 2000, 2000), (0, 0, 0))) == 1


def test_repro_7xc5b_the_first_request_holds_no_cut_the_rotated_chunk_does(pfo):
    """RED before: multi_choose / rotate_requests did not exist; multi_cuts -> [] -> reason=multi_first_short, sequential."""
    fb = _fb()
    assert pfo.multi_cuts(fb, [8192], 2048) == [] and pfo.multi_cuts(fb, [4096], 2048) == []  # nothing inside the 131-row first request
    cuts, front = pfo.multi_choose(fb, [8192], 0, 2048)
    assert cuts == [8192] and front is not None
    k, fb_rot, base = front
    assert (k, base) == (2, 156) and fb_rot.extend_seq_lens_cpu == [16128, 131, 25]


def test_a_chunk_with_a_cut_in_its_first_request_is_not_rotated(pfo):
    cuts, front = pfo.multi_choose(_fb((3941, 256), (192, 0)), [2048], 0, 2048)
    assert cuts == [2048] and front is None  # the formhp-latte-1029 form, unchanged


def test_a_chunk_whose_longest_request_holds_no_cut_either_stays_sequential(pfo):
    cuts, front = pfo.multi_choose(_fb((1728, 2112, 2112, 2240), (0, 0, 0, 0)), [4096], 0, 2048)
    assert cuts == [] and front is None  # no request holds 2 x 2048 rows


def test_the_switch_off_is_the_old_multi_first_short(pfo, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_MULTI_FRONT", "0")
    assert pfo.multi_choose(_fb(), [8192], 0, 2048) == ([], None)


# ---------------------------------------------------------------------------------------------------------------------------
# 2. the rotated chunk
# ---------------------------------------------------------------------------------------------------------------------------
def test_rotation_moves_every_per_request_and_per_token_field(pfo):
    fb = _fb()
    r, base = pfo.rotate_requests(fb, 2)
    assert base == 156 and r.batch_size == 3
    assert r.extend_seq_lens_cpu == [16128, 131, 25] and r.extend_prefix_lens_cpu == [21000, 0, 0]
    assert r.extend_seq_lens.tolist() == [16128, 131, 25] and r.extend_prefix_lens.tolist() == [21000, 0, 0]
    assert r.extend_start_loc.tolist() == [0, 16128, 16259]
    assert r.seq_lens.tolist() == [37128, 131, 25] and r.seq_lens_cpu.tolist() == [37128, 131, 25]
    assert r.seq_lens_sum == fb.seq_lens_sum and r.req_pool_indices.tolist() == [9, 7, 8]
    assert torch.equal(r.input_ids, torch.cat([torch.arange(156, T), torch.arange(0, 156)]))
    assert torch.equal(r.out_cache_loc, torch.cat([torch.arange(1156, 1000 + T), torch.arange(1000, 1156)]))
    assert torch.equal(r.positions, torch.cat([torch.arange(21000, 37128), torch.arange(0, 131), torch.arange(0, 25)]))
    # the parent is untouched
    assert fb.extend_seq_lens_cpu == list(LENS) and fb.req_pool_indices.tolist() == [7, 8, 9]
    assert torch.equal(fb.input_ids, torch.arange(T)) and fb.extend_start_loc.tolist() == [0, 131, 156]


def test_rotation_by_a_middle_request(pfo):
    lens, pres = (300, 4096, 700), (10, 200, 0)
    r, base = pfo.rotate_requests(_fb(lens, pres), 1)
    assert base == 300 and r.extend_seq_lens_cpu == [4096, 700, 300] and r.extend_prefix_lens_cpu == [200, 0, 10]
    assert r.extend_start_loc.tolist() == [0, 4096, 4796] and r.req_pool_indices.tolist() == [8, 9, 7]
    assert torch.equal(r.positions, torch.cat([torch.arange(200, 4296), torch.arange(0, 700), torch.arange(10, 310)]))


def test_per_request_lists_follow_their_request(pfo):
    from test_formhp_stagepersist_fix_1103 import _real_fb_multi

    fb = _real_fb_multi(lens=(40, 12, 90), pres=(8, 0, 4), ends=(60, 12, 200))
    r, base = pfo.rotate_requests(fb, 2)
    assert r.rids == ["r2", "r0", "r1"] and r.kvs_end_lens == [200, 60, 12] and base == 52
    assert fb.rids == ["r0", "r1", "r2"]


def test_the_ranges_of_the_rotated_chunk_are_views_and_the_cat_puts_the_rows_back(pfo):
    x = torch.arange(T * 3).reshape(T, 3)
    base = 156
    bounds = [0, 8192, T]
    views = pfo.rotated_range_views(x, base, bounds, 0)
    assert torch.equal(views[0], x[base: base + 8192]) and views[0].data_ptr() == x[base].data_ptr()  # a view: no copy
    assert torch.equal(views[1], torch.cat([x[base + 8192:], x[:base]]))  # the one range that wraps
    assert torch.equal(pfo.cat_unrotated(views, base), x)  # round trip through the SAME cat
    v3 = pfo.rotated_range_views(x, base, [0, 4096, 10240, T], 0)
    assert torch.equal(pfo.cat_unrotated(v3, base), x)
    assert torch.equal(pfo.rotated_range_views(x.t().contiguous(), base, bounds, 1)[1], torch.cat([x.t()[:, base + 8192:], x.t()[:, :base]], dim=1))
    assert [int(v.shape[0]) for v in pfo.rotated_range_views(x, 0, bounds, 0)] == [8192, T - 8192] and pfo.cat_unrotated(v3[:1], 0).shape[0] == 4096


def test_rotation_refuses_k0_and_a_single_request_by_name(pfo):
    with pytest.raises(pfo.ForwardBatchSplitRefused, match="multi_rotate_k"):
        pfo.rotate_requests(_fb(), 0)
    with pytest.raises(pfo.ForwardBatchSplitRefused, match="batch_size"):
        pfo.rotate_requests(_fb((500,), (0,)), 0)


# ---------------------------------------------------------------------------------------------------------------------------
# 3. the children of the rotated chunk (the existing multi wavefront, unchanged)
# ---------------------------------------------------------------------------------------------------------------------------
def test_children_of_the_rotated_chunk_cut_inside_the_long_request(pfo):
    fb = _fb()
    cuts, (k, r, base) = pfo.multi_choose(fb, [8192], 0, 2048)
    a, b = pfo.build_children_multi(r, cuts[0], track_chunk=64)
    assert a.batch_size == 1 and a.extend_seq_lens_cpu == [8192] and a.extend_prefix_lens_cpu == [21000]
    assert a.req_pool_indices.tolist() == [9] and torch.equal(a.input_ids, torch.arange(156, 156 + 8192))
    assert b.batch_size == 3 and b.extend_seq_lens_cpu == [7936, 131, 25] and b.extend_prefix_lens_cpu == [29192, 0, 0]
    assert b.extend_start_loc.tolist() == [0, 7936, 8067] and b.req_pool_indices.tolist() == [9, 7, 8]
    assert a.extend_num_tokens + b.extend_num_tokens == T


def test_the_children_rows_unrolled_are_the_parents_rows(pfo):
    fb = _fb()
    cuts, (k, r, base) = pfo.multi_choose(fb, [4096, 10240], 0, 2048)
    assert cuts == [4096, 10240]
    fbs = pfo.build_children_multi_k(r, cuts, track_chunk=64)
    assert [c.extend_seq_lens_cpu for c in fbs] == [[4096], [6144], [5888, 131, 25]]
    got = pfo.cat_unrotated(pfo.rotated_range_views(fb.input_ids, base, [0, 4096, 10240, T], 0), base)
    assert torch.equal(got, fb.input_ids)
    assert torch.equal(torch.cat([c.input_ids for c in fbs]), torch.cat([fb.input_ids[base:], fb.input_ids[:base]]))


def test_the_track_of_the_long_request_is_the_usual_one(pfo):
    # the request end is the track point (mask on for every request >= 64 rows, schedule_batch.py): the long request's belongs to B
    # (boundary past the cut, cut % 64 == 0 -- the reason the request goes to the FRONT), the short requests' stay on B unchanged
    fb = _fb(seqlens=(131, 25, 21000 + 16128), mask=[True, False, True])
    cuts, (k, r, base) = pfo.multi_choose(fb, [8192], 0, 2048)
    assert r.mamba_track_mask.tolist() == [True, True, False] and r.mamba_track_indices.tolist() == [22, 20, 21]
    a, b = pfo.build_children_multi(r, cuts[0], track_chunk=64)
    assert a.mamba_track_mask is None and b.mamba_track_mask.tolist() == [True, True, False]
    assert fb.mamba_track_mask.tolist() == [True, False, True]  # the parent's mask untouched


def test_why_not_a_cut_inside_the_later_request_the_track_grid(pfo):
    """The alternative the first version tried: cut the later request in place -- m = 8192 - 156 = 8036 is no multiple of 64."""
    fb = _fb(seqlens=(131, 25, 21000 + 16128), mask=[True, False, True])
    with pytest.raises(pfo.ForwardBatchSplitRefused, match="track_grid"):
        pfo.build_children_multi(pfo.rotate_requests(fb, 2)[0], 8036, track_chunk=64)


# ---------------------------------------------------------------------------------------------------------------------------
# 4. the PLE batch
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("lens,k", [((900, 400, 3000), 2), ((300, 2000, 700), 1), ((50, 60, 70, 3000), 3)])
def test_the_rotated_ple_batch_keeps_every_tokens_ngram_window(lens, k):
    import msgspec

    Q, parent, toks = _ple_parent(lens=lens, ctx_w=2)
    parent = msgspec.structs.replace(parent, state_indices=torch.tensor([3, 4, 5, 6][: len(lens)]))  # one slot per request
    rot = Q._rotate_ple_batch(parent, k, list(lens))
    base = sum(lens[:k])
    Tn = sum(lens)
    want = _windows(parent, toks, 0)
    got = _windows(rot, toks, 0)
    # rotated token i is original token (i + base) % T: the same window
    assert {(i + base) % Tn: w for i, w in got.items()} == want
    assert rot.lengths.tolist() == list(lens[k:]) + list(lens[:k])
    assert rot.state_indices.tolist() == (parent.state_indices.tolist()[k:] + parent.state_indices.tolist()[:k])
    assert int(rot.req_indices[0]) == 0 and int(rot.token_offsets[0]) == 0 and rot.row_width == parent.row_width


def test_the_rotated_ple_batch_splits_like_the_rotated_forward_batch():
    lens = (900, 400, 3000)
    Q, parent, toks = _ple_parent(lens=lens, ctx_w=2)
    rot = Q._rotate_ple_batch(parent, 2, list(lens))
    rl = [3000, 900, 400]
    m1, m2 = 1024, 2048
    a, rest = Q._split_ple_batch_multi(rot, m1, rl)
    b, c = Q._split_ple_batch_multi(rest, m2 - m1, [rl[0] - m1] + rl[1:])
    want = _windows(rot, toks, 0)
    assert {**_windows(a, toks, 0), **_windows(b, toks, m1), **_windows(c, toks, m2)} == want


def test_the_ple_rotation_refuses_a_layout_it_does_not_know_by_name():
    Q, parent, toks = _ple_parent(lens=(900, 400, 3000))
    with pytest.raises(Exception, match="ple_layout_rotate"):
        Q._rotate_ple_batch(parent, 0, [900, 400, 3000])
    with pytest.raises(Exception, match="ple_layout_rotate"):
        Q._rotate_ple_batch(parent, 2, [900, 400, 2999])


# ---------------------------------------------------------------------------------------------------------------------------
# 5. the model entry and the instrument
# ---------------------------------------------------------------------------------------------------------------------------
def test_the_model_entry_chooses_builds_views_and_cats_once_in_that_order():
    from flliper.srt.models import qwen4_exp as Q

    src = inspect.getsource(Q)
    i_choose = src.index("_pfo.multi_choose(forward_batch, list(cuts), a0, _min)")
    i_reason = src.index('reason = "multi_first_short"')
    i_note = src.index("_pfo.note_multi_front(rotated_front[1], rotated_front[0], K)")
    i_views = src.index("_pfo.rotated_range_views(hidden_states, rotated_front[0], wf.bounds, 0)")
    i_cat = src.index("_pfo.cat_unrotated(list(outs), rb)")
    assert i_choose < i_reason < i_note < i_views < i_cat
    assert "_pfo.cat_unrotated(list(xs), rb) for xs in zip(*aux)" in src
    assert "roll_front_rows" not in src and "unroll_rows" not in src  # no whole-chunk copy before or after the layer loop
    assert "ple_batch = ple_rot" in src and "_rotate_ple_batch(" in src and "note_rot_geometry(" in src


def test_multi_front_is_counted_and_logged(pfo, caplog):
    import logging

    n0 = pfo.multi_front_count()
    with caplog.at_level(logging.INFO, logger=pfo.logger.name):
        pfo.note_multi_front(2, 156, 2)
    assert pfo.multi_front_count() == n0 + 1
    if n0 < 8:
        assert any("MULTI-FRONT request 2 moved to the front (156 rows" in r.getMessage() for r in caplog.records)


def test_multi_switch_off_still_refuses_a_multi_request_chunk(pfo, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_MULTI", "0")
    assert pfo.multi_refusal(_fb()) == "batch_size"


def test_the_env_switch_is_declared_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_PF_OVERLAP_MULTI_FRONT.get() is True


# ---------------------------------------------------------------------------------------------------------------------------
# 6. ALLOCATIONS: nothing beyond the booked rotation term (no runtime allocation past the main distributor)
# ---------------------------------------------------------------------------------------------------------------------------
class _Spy(torch.utils._python_dispatch.TorchDispatchMode):
    """Bytes of every NEW storage an op creates (an output whose storage is none of the op's inputs' = a view is free)."""

    def __init__(self):
        super().__init__()
        self.bytes = 0
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        ins = {t.untyped_storage().data_ptr() for t in torch.utils._pytree.tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)}
        for t in torch.utils._pytree.tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.numel() and t.untyped_storage().data_ptr() not in ins:
                n = t.untyped_storage().nbytes()
                self.bytes += n
                self.ops.append((str(func), n))
        return out


@pytest.fixture
def _geom(pfo):
    old = dict(pfo._ROT)
    pfo.note_rot_geometry(2 * 64 * 2)  # a stream row of 256 B (hc 2, hidden 64, bf16-sized) -- the spy counts exact bytes
    yield 256
    pfo._ROT.update(old)


def test_allocations_of_the_input_side_are_only_the_last_range_and_within_the_booked_term(pfo, _geom):
    """Spy on the rotated chunk's input: hidden stream + positions as the ranges the wavefront gets. Allocated: the LAST range (the
    wrap) only. Booked: pfo.rot_term_bytes(T) = (T - sub) rows of the stream + the index-tensor allowance."""
    x = torch.zeros(T, 2, 64, dtype=torch.bfloat16)
    pos = torch.arange(T)
    bounds = [0, 8192, T]
    with _Spy() as spy:
        pfo.rotated_range_views(x, 156, bounds, 0)
        pfo.rotated_range_views(pos, 156, bounds, 0)
    last = (T - 8192) * _geom + (T - 8192) * 8
    assert spy.bytes == last, spy.ops
    assert spy.bytes <= pfo.rot_term_bytes(T)
    assert pfo.rot_term_bytes(T) == (T - 2048) * _geom + pfo.ROT_META_BYTES_PER_ROW * T


def test_allocations_of_the_output_side_are_the_one_cat_the_unrotated_chunk_makes(pfo, _geom):
    x = torch.zeros(T, 2, 64, dtype=torch.bfloat16)
    views = pfo.rotated_range_views(x, 156, [0, 8192, T], 0)
    with _Spy() as spy_rot:
        pfo.cat_unrotated(views, 156)
    plain = [x[:8192], x[8192:]]
    with _Spy() as spy_plain:
        pfo.cat_unrotated(plain, 0)
    assert spy_rot.bytes == spy_plain.bytes == T * _geom, (spy_rot.ops, spy_plain.ops)  # no second copy, no unroll pass


def test_allocations_of_the_batch_metadata_stay_within_the_per_row_allowance(pfo):
    Q, ple, _toks = _ple_parent(lens=LENS, ctx_w=2)
    fb = _fb(seqlens=(131, 25, 21000 + 16128), mask=[True, False, True])
    with _Spy() as spy:
        r, base = pfo.rotate_requests(fb, 2)
        Q._rotate_ple_batch(ple, 2, list(LENS))
    assert spy.bytes <= pfo.ROT_META_BYTES_PER_ROW * T, (spy.bytes, spy.ops)


def test_the_pass_price_books_the_rotation_term(_geom):
    from flliper.srt import formhp_pf_overlap as pfo
    from flliper.srt import formhp_pfpool as pp

    assert pp.rot_term_bytes(T) == pfo.rot_term_bytes(T) > 0
    assert pp.rot_term_bytes(2048) == 0 and pp.rot_term_bytes(4095) == 0  # below the wavefront rows: nothing
    assert "rot" in pp.price_parts(T)


def test_the_rotation_term_is_zero_with_the_switch_off(pfo, _geom, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_MULTI_FRONT", "0")
    assert pfo.rot_term_bytes(T) == 0
