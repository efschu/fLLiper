"""formhp-wf1b5-1114 -- the prefill wavefront ran in 0 % of the chunks >= 4096 tokens in the 1114 boots (FORMHP-PFOVERLAP
``mode=sequential reason=field:mamba_track_mask_cpu``: 14 of 20 / 5 of 9 / 15 of 16 chunks >= 4096 in d52c64d9a4 / 273c6c6c43 /
23616c8203; the 1112 boot 318cbebc53 ran 5 of 7 as wavefront).

Cause (formhp_pf_overlap.batch_refusal, the new-field guard): ``ForwardBatch.mamba_track_mask_cpu`` / ``mamba_track_seqlens_cpu``
(plain-list mirrors of the track tensors, added 11.11. by the PF2b track_cuts change effe9ac812) were in none of the known-field sets, so
every chunk with a track mask was refused by name. Fix: both are REWRITTEN for the child (they follow the tensors they mirror).

RED before the fix: test 1 (``field:mamba_track_mask_cpu``), tests 2-5 (refused / mirrors copied unchanged to a child without the track).
"""

from __future__ import annotations

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_latte_1029 import _fb_multi  # noqa: E402,F401

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def pfo():
    from flliper.srt import formhp_pf_overlap as m

    return m


@pytest.fixture(autouse=True)
def _switch(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_MULTI_FRONT", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_MULTI", raising=False)


def _one(T=9039, p=0, seqlen=None, on=True, mirrors=True):
    """The one-request chunk of the boot (round=2804: tokens=9039): a scheduler batch with the track tensors AND their mirrors."""
    fb = _fb_multi(lens=(T,), pres=(p,), seqlens=None)
    fb.reqs = [object()]  # init_new sets ForwardBatch.reqs on EVERY extend (formhp-pf2b-s3-1112 F1)
    if seqlen is not None:
        fb.mamba_track_indices = torch.tensor([20])
        fb.mamba_track_mask = torch.tensor([on])
        fb.mamba_track_seqlens = torch.tensor([seqlen], dtype=torch.int64)
        if mirrors:
            fb.mamba_track_mask_cpu = [bool(on)]
            fb.mamba_track_seqlens_cpu = [int(seqlen)]
    return fb


# 1. the repro: the boot's chunk is no longer refused --------------------------------------------------------------------------
def test_the_boot_chunk_with_track_mirrors_is_not_refused(pfo):
    fb = _one(T=9039, p=0, seqlen=9039)
    assert pfo.batch_refusal(fb) is None  # RED before: "field:mamba_track_mask_cpu"


@pytest.mark.parametrize("seqlen,owner,child_seqlen", [(2001, 0, 2001), (4100, 0, 4096), (6001, 1, 6001), (9039, 1, 9039)])
def test_the_mirrors_follow_the_tensors_into_the_owner_child(pfo, seqlen, owner, child_seqlen):
    fb = _one(T=9039, p=0, seqlen=seqlen)
    kids = pfo.build_children(fb, 4096, track_chunk=64)
    own, other = kids[owner], kids[1 - owner]
    assert own.mamba_track_mask is not None and own.mamba_track_mask_cpu == [True]
    assert own.mamba_track_seqlens_cpu == own.mamba_track_seqlens.tolist()
    assert other.mamba_track_mask is None and other.mamba_track_mask_cpu is None and other.mamba_track_seqlens_cpu is None
    assert fb.mamba_track_mask_cpu == [True] and fb.mamba_track_seqlens_cpu == [seqlen]  # the parent is untouched


def test_the_mirrors_of_a_masked_off_track_reach_no_child(pfo):
    fb = _one(T=9039, p=0, seqlen=5000, on=False)
    a, b = pfo.build_children(fb, 4096, track_chunk=64)
    for c in (a, b):
        assert c.mamba_track_mask is None and c.mamba_track_mask_cpu is None and c.mamba_track_seqlens_cpu is None


def test_a_parent_without_mirrors_keeps_none(pfo):
    fb = _one(T=9039, p=0, seqlen=9039, mirrors=False)
    a, b = pfo.build_children(fb, 4096, track_chunk=64)
    assert a.mamba_track_mask_cpu is None and b.mamba_track_mask_cpu is None and b.mamba_track_seqlens_cpu is None


FIELDS = ("mamba_track_indices", "mamba_track_mask", "mamba_track_seqlens", "mamba_track_mask_cpu", "mamba_track_seqlens_cpu")


def _track(c):
    return [v.tolist() if isinstance(v, torch.Tensor) else v for v in (getattr(c, k, None) for k in FIELDS)]


@pytest.mark.parametrize("on,seqlen", [(True, 2001), (True, 6001), (True, 9039), (False, 5000)])
def test_the_cut_never_asks_the_card_for_what_the_scheduler_has_in_its_lists(pfo, monkeypatch, on, seqlen):
    """nemochonk-1224 (95B, 200k prompt, 24.12.2026): one read a cut waited 3.3-6.1 ms for the work queued in front of it, in every pause between two pieces. The children are the ones the read gave."""
    lens, seqs = (8192, 131, 25), (seqlen, 131, 25)

    def cut():
        one = pfo.build_children_k(_one(T=9039, p=0, seqlen=seqlen, on=on, mirrors=lists), (3008, 6016), track_chunk=64)
        many = _fb_multi(lens=lens, pres=(0, 0, 0), seqlens=(min(seqlen, 8192), *seqs[1:]), mask=[on, False, True])
        if lists:
            many.mamba_track_mask_cpu, many.mamba_track_seqlens_cpu = [on, False, True], [min(seqlen, 8192), *seqs[1:]]
        return [*one, *pfo.build_children_multi(many, 4096, track_chunk=64)]

    lists = False
    read = [_track(c)[:3] for c in cut()]
    lists = True

    def no(*_a, **_k):
        raise AssertionError("asked the card")

    monkeypatch.setattr(pfo.torch, "stack", no)
    got = [_track(c) for c in cut()]
    assert [g[:3] for g in got] == read
    assert all(g[3] == g[1] and g[4] == g[2] for g in got)                      # each child's lists say what its tensors say
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_TRACK_LISTS", "0")
    with pytest.raises(AssertionError, match="asked the card"):                 # switched off: the read of before
        cut()
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_TRACK_LISTS")
    lists = False
    with pytest.raises(AssertionError, match="asked the card"):                 # without the lists the read stays
        cut()


# 2. the multi-request cut -----------------------------------------------------------------------------------------------------
def test_the_multi_cut_gives_a_the_first_entry_and_b_the_rest(pfo):
    fb = _fb_multi(lens=(8192, 131, 25), pres=(0, 0, 0), seqlens=(8192, 131, 25), mask=[True, False, True])
    fb.mamba_track_mask_cpu = [True, False, True]
    fb.mamba_track_seqlens_cpu = [8192, 131, 25]
    assert pfo.multi_refusal(fb) is None
    a, b = pfo.build_children_multi(fb, 4096, track_chunk=64)
    # r0's boundary (8192 = the chunk end) is B's: A carries no track, B keeps the parent's list
    assert a.mamba_track_mask is None and a.mamba_track_mask_cpu is None and a.mamba_track_seqlens_cpu is None
    assert b.mamba_track_mask_cpu == [True, False, True] and b.mamba_track_seqlens_cpu == [8192, 131, 25]
    fb2 = _fb_multi(lens=(8192, 131, 25), pres=(0, 0, 0), seqlens=(2001, 131, 25), mask=[True, False, True])
    fb2.mamba_track_mask_cpu = [True, False, True]
    fb2.mamba_track_seqlens_cpu = [2001, 131, 25]
    a, b = pfo.build_children_multi(fb2, 4096, track_chunk=64)  # r0's boundary 1984 < m: A owns it
    assert a.mamba_track_mask_cpu == [True] and a.mamba_track_seqlens_cpu == [2001]
    assert b.mamba_track_mask_cpu == [False, False, True] and b.mamba_track_seqlens_cpu == [2001, 131, 25]
    assert b.mamba_track_mask.tolist() == b.mamba_track_mask_cpu


def test_the_rotation_rolls_the_mirrors_with_the_tensors(pfo):
    fb = _fb_multi(lens=(131, 25, 8192), pres=(0, 0, 0), seqlens=(131, 25, 8192), mask=[True, False, True])
    fb.mamba_track_mask_cpu = [True, False, True]
    fb.mamba_track_seqlens_cpu = [131, 25, 8192]
    r, base = pfo.rotate_requests(fb, 2)
    assert r.mamba_track_mask_cpu == r.mamba_track_mask.tolist() == [True, True, False]
    assert r.mamba_track_seqlens_cpu == r.mamba_track_seqlens.tolist() == [8192, 131, 25]


# 3. the host check names a stale mirror ---------------------------------------------------------------------------------------
def test_a_child_with_mirrors_but_no_track_is_a_named_violation(pfo):
    fb = _one(T=9039, p=0, seqlen=9039)
    a, b = pfo.build_children(fb, 4096, track_chunk=64)
    stale = b if a.mamba_track_mask is not None else a
    stale.mamba_track_mask_cpu = [True]
    bad = pfo.split_violation(fb, a, b, 4096, track=(9039, 64), track_owner=1 if stale is a else 0,
                              track_seqlens=(9039, 9039))
    assert bad is not None and bad[0] == "track_mirror"


# 4. the other unknown fields stay refused by name ----------------------------------------------------------------------------
def test_an_unknown_field_is_still_refused_by_name(pfo):
    fb = _one(T=9039, p=0, seqlen=9039)
    fb.input_embeds = torch.zeros(9039, 4)
    assert pfo.batch_refusal(fb) == "field:input_embeds"


# 5. the NEXT unknown field of every real chunk: ForwardBatch.reqs (set by init_new on every extend since 11-12) -----------------
def test_reqs_is_carried_not_refused_and_range_a_gets_r0_only(pfo):
    r0, r1, r2 = object(), object(), object()
    fb = _fb_multi(lens=(8192, 131, 25), pres=(0, 0, 0), seqlens=(2001, 131, 25), mask=[True, False, True])
    fb.reqs = [r0, r1, r2]
    assert pfo.batch_refusal(_one()) is None and pfo.multi_refusal(fb) is None
    a, b = pfo.build_children_multi(fb, 4096, track_chunk=64)
    assert a.reqs == [r0] and b.reqs == [r0, r1, r2] and fb.reqs == [r0, r1, r2]
    one = _one(T=9039, p=0, seqlen=9039)
    ka, kb = pfo.build_children(one, 4096, track_chunk=64)
    assert ka.reqs is one.reqs and kb.reqs is one.reqs


def test_the_rotation_rolls_reqs_with_the_requests(pfo):
    r0, r1, r2 = object(), object(), object()
    fb = _fb_multi(lens=(131, 25, 8192), pres=(0, 0, 0))
    fb.reqs = [r0, r1, r2]
    r, base = pfo.rotate_requests(fb, 2)
    assert r.reqs == [r2, r0, r1]


def test_the_boot_chunk_runs_the_whole_cut_without_a_refusal(pfo):
    """The 273c6c6c43 / 23616c8203 chunk shape end to end: scheduler batch (reqs + track tensors + mirrors) -> refusal None -> two children."""
    fb = _one(T=9039, p=0, seqlen=9039)
    assert pfo.batch_refusal(fb) is None
    a, b = pfo.build_children(fb, 4096, track_chunk=64)
    assert a.extend_seq_lens_cpu == [4096] and b.extend_seq_lens_cpu == [4943]
