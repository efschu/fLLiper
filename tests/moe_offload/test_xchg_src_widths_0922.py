"""The holder card only applies to the TARGET -- the source shards blindly.

fnFL2w36/w37, group D as SOURCE (direction=tp_to_pp), form A
(`--rank-tp-ratio 1,0,0`: all Dense on rank 0, the 3080s are pure
expert workers):

    W68 PdFlipXchgPlanDisagree: lane src=1 dst=1 tag='weights_9':
    33 of 37 descs have no address on the side this rank owns
    (first: model.layers.29.attn_hyper_connection.block_inject_weight.weight)

D TP1s address book holds 600 names, ALL `mlp.experts.*`; TP0s manifest
2011 entries against 408. The Dense tensors sit entirely on rank 0 --
the plan nevertheless demands them from rank 1, because `_blocks_of`
only reads the per-tensor width vector on the target side:

    if is_dst and geom.dst_widths is not None:

The comment at xsn54 says it itself: "the SOURCE side keeps its
every-rank shape until its own defect is measured". It is measured
now: two boots, both times all three P ranks dead, because D never
deposited the lane and P ran 90 s into the time budget.
"""

import pytest

from flliper.srt.pdflip import weight_exchange as wx


def _form_a_layout():
    """Group D: three cards, TP shape -- that's how the join plans them today."""
    return wx.GroupLayout(name="D", cards=(0, 1, 2), tp_size=3)


def _dense_geom(**kw):
    """A dense tensor, as layer 29 presents it: sharded axis, but
    under form A ONLY rank 0 carries it (widths 4096,0,0)."""
    return wx.ParamGeom(
        name="model.layers.29.linear_attn.out_proj.weight_packed",
        tag="weights_9", shard_axis=0,
        rows_full=4098, cols_full=1024, itemsize=2, **kw)


def test_source_honours_the_holder_map(monkeypatch):
    """THE CASE THAT KILLED w36 AND w37."""
    geom = _dense_geom(src_widths=(4098, 0, 0))
    blocks = wx._blocks_of(geom, _form_a_layout(), is_dst=False)
    assert len(blocks) == 3, "three ranks, three block lists"
    assert sum(b.size for b in blocks[0]) == 4098, (
        "rank 0 HOLDS the tensor whole")
    assert sum(b.size for b in blocks[1]) == 0, (
        "rank 1 holds no Dense under Form A -- does it get bytes here, "
        "requires the lane it later from it (w37: 33 of 37 descs have "
        "no address on the side this rank owns)")
    assert sum(b.size for b in blocks[2]) == 0, "Rang 2 ebenso"


def test_target_stays_unchanged(monkeypatch):
    """The reverse direction P->D must NICHT change (dst_widths since forever)."""
    geom = _dense_geom(dst_widths=(4098, 0, 0))
    blocks = wx._blocks_of(geom, _form_a_layout(), is_dst=True)
    assert sum(b.size for b in blocks[0]) == 4098
    assert sum(b.size for b in blocks[1]) == 0
    assert sum(b.size for b in blocks[2]) == 0


def test_without_map_source_still_shards(monkeypatch):
    """Without a width vector the generic split stays -- otherwise the
    first test only checks that something is empty."""
    geom = _dense_geom()
    blocks = wx._blocks_of(geom, _form_a_layout(), is_dst=False)
    assert all(sum(b.size for b in r) > 0 for r in blocks), (
        "without the holder card the plan still distributes over all ranks -- this "
        "Form is the correct one for a real TP group")


def _tensor(widths, shard_axis=0):
    """An XchgTensor, as the join builds it."""
    from flliper.srt.pdflip import xchg_manifest as xm
    return xm.JoinedTensor(
        param_name="model.layers.29.linear_attn.out_proj.weight_packed",
        tensor_class="LinearBase", tag="weights_9", itemsize=2,
        rows_full=4098, cols_full=1024, shard_axis=shard_axis,
        pp_stage=1, tp_widths=tuple(widths), pp_card=1)


def test_geom_carries_map_both_directions():
    """The join must pass along the widths on THE side that is currently source."""
    t = _tensor((4098, 0, 0))
    g_src = t.geom(tp_is_dst=False)   # D->P: the TP group is SOURCE
    g_dst = t.geom(tp_is_dst=True)    # P->D: the TP group is TARGET
    assert g_src.src_widths == (4098, 0, 0), (
        "without this card the plan demands Dense from a rank that "
        "does not hold -- the w36/w37 death")
    assert g_src.dst_widths is None, "as source the target card is not involved"
    assert g_dst.dst_widths == (4098, 0, 0), "the reverse direction stays as it was"
    assert g_dst.src_widths is None
