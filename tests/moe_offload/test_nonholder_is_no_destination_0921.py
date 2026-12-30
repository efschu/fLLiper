"""(fnFL2w7, 21.09.): a non-holder is no target, even if the shape is
called REPLICATED.

Since a subset of the TP group may hold a tensor, as long as all
holders carry it WHOLLY -- under form A this is the normal case: the
attention host holds every dense weight, the expert workers none. The
join enters this as a width vector (w, 0, 0).

This vector never reached `_blocks_of`: `geom()` set `dst_widths` only
for `self.sharded`, and REPLICATED is not sharded. So the plan fell back
to an even split across ALL ranks and addressed cards
that do not have the tensor at all.

MEASURED on fnFL2w7:
    lane=c1 descs=37  slot_bytes=81.466.808
    lane=c2 descs=113 slot_bytes=237.381.840
    both fail at layers.29/42.attn_hyper_connection.block_inject_weight
and the manifests of the same boot say:
    D rank0 = 384 such tensors, D rank1 = 0, D rank2 = 0.
P ran into its full lane budget, then W29 on resume_memory_occupation,
0/6 ranks.
"""

from flliper.srt.pdflip import weight_exchange as wx
from flliper.srt.pdflip import xchg_manifest as xm


def _joined(widths, axis, name="model.layers.0.attn_hyper_connection.w"):
    return xm.JoinedTensor(
        param_name=name, tensor_class="Linear", tag="weights_0", itemsize=2,
        rows_full=sum(widths) or 4, cols_full=8, shard_axis=axis,
        pp_stage=0, tp_widths=tuple(widths), pp_card=0,
    )


def test_a_replicated_solo_holder_carries_its_zero_widths():
    """The measured Form-A case: only rank 0 holds, the widths say it,
    and they must get through to the plan."""
    t = _joined((4, 0, 0), wx.REPLICATED)
    assert t.geom(tp_is_dst=True).dst_widths == (4, 0, 0)


def test_a_replicated_tensor_every_rank_holds_stays_unchanged():
    """The opposite direction: without zero width the fix changes nothing -- a
    real replica stays a replica without dst_widths."""
    t = _joined((4, 4, 4), wx.REPLICATED)
    assert t.geom(tp_is_dst=True).dst_widths is None


def test_an_ordinary_cut_still_carries_its_widths():
    """The sharded path was never broken and stays as it was."""
    t = _joined((2, 1, 1), wx.ROWS)
    assert t.geom(tp_is_dst=True).dst_widths == (2, 1, 1)


def test_mixed_fused_stays_exempt():
    """MIXED_FUSED does not read dst_widths and its outer widths do not
    sum up to rows_full -- the fix must not drag this in, otherwise
    validate() refuses a healthy geometry.

    Checked against the SOURCE TEXT instead of a built geometry: a
    MIXED_FUSED geometry built from synthetic widths already falls in
    `validate()`, so building it would hide the exception instead of
    showing it."""
    import inspect

    src = inspect.getsource(xm.JoinedTensor.geom)
    i_mixed = src.index("self.shard_axis != wx.MIXED_FUSED")
    i_zero = src.index("any(int(w) == 0 for w in self.tp_widths)")
    assert i_mixed < i_zero, (
        "the MIXED_FUSED exception must come BEFORE the zero-width clause "
        "and bind them with `and`")


def test_the_source_side_is_untouched():
    """dst_widths is a TARGET statement; the source does not read it."""
    t = _joined((4, 0, 0), wx.REPLICATED)
    assert t.geom(tp_is_dst=False).dst_widths is None
