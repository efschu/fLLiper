"""#74 (21.09.): the zero-pad expert is a cut, not a conflict.

fnFL2w1 reached P READY 159,0 s, D READY 237,0 s, Front 9,1 s and the
FIRST FLIP -- and died on Wake:

    W68 PdFlipXchgPlanDisagree: model.layers.0.mlp.experts.w13_weight_shape:
    the PP side holds (512, 2) and the TP rows hold
    [(61, 2), (227, 2), (227, 2)]      61+227+227 = 515 against 512

Both sides are CORRECT and describe the same thing differently. The rule
stands in the tree itself (`expert_store.global_rows`):

    ``pad=True`` is the generic expert-dim shard: local 0 is the zero pad
    expert (no row), local i >= 1 is global ``lo + i - 1``. ``pad=False`` is
    an unsharded layer (a PP stage holding every expert).

Group P runs the layer unsharded (512, no pad), group D shards the
expert dimension (60/226/226 from `--rank-moe-ratio`) and carries per rank the
zero row at local 0 -- 515 = 512 + 3 ranks.
"""

import pytest

from flliper.srt.pdflip import xchg_manifest as xm
from flliper.srt.pdflip import weight_exchange as wx


def _piece(name, rows, cols=2, itemsize=8):
    return xm.ManifestPiece(
        param_name=name, tensor_class="CompressedTensorsWNA16MoE",
        rows_full=int(rows), cols_full=int(cols), itemsize=int(itemsize),
        tag="weights_0", nbytes=int(rows) * int(cols) * int(itemsize),
    )


EXPERT = "model.layers.0.mlp.experts.w13_weight_shape"


def test_the_measured_w1_shapes_classify_as_a_row_cut():
    """The boot's numbers that decided the flip."""
    whole = _piece(EXPERT, 512)
    cut = [_piece(EXPERT, 61), _piece(EXPERT, 227), _piece(EXPERT, 227)]
    axis, rows_full, cols_full, widths, pad = xm._axis_of(EXPERT, whole, cut)
    assert axis == wx.ROWS
    assert widths == (61, 227, 227)
    assert pad == 3          # exactly one zero row per rank
    assert rows_full == 515  # the sharded page, padding included


def test_a_genuine_skew_still_refuses():
    """ONE rank with one row too many is not padding, but conflict -- and
    exactly the direction of danger the message itself warns against ('a
    tolerance band here would read a genuine disagreement as padding')."""
    whole = _piece(EXPERT, 512)
    cut = [_piece(EXPERT, 62), _piece(EXPERT, 227), _piece(EXPERT, 227)]  # 516-3=513
    with pytest.raises(wx.PdFlipXchgPlanDisagree):
        xm._axis_of(EXPERT, whole, cut)


def test_only_expert_tensors_may_carry_the_pad():
    """The convention belongs to the expert shard. A qkv_proj with the same
    number pattern stays a discord -- otherwise the fix swallows exactly the
    three-row skew that the `_padded` comment records as a near-accident.
    """
    nm = "model.layers.0.self_attn.qkv_proj.weight"
    whole = _piece(nm, 512)
    cut = [_piece(nm, 61), _piece(nm, 227), _piece(nm, 227)]
    with pytest.raises(wx.PdFlipXchgPlanDisagree):
        xm._axis_of(nm, whole, cut)


def test_a_rank_of_width_one_is_all_pad_and_refuses():
    """Width 1 would mean: only the zero row, no real expert. This
    branch cannot vouch for that."""
    whole = _piece(EXPERT, 2)
    cut = [_piece(EXPERT, 1), _piece(EXPERT, 2), _piece(EXPERT, 2)]  # 5-3=2
    with pytest.raises(wx.PdFlipXchgPlanDisagree):
        xm._axis_of(EXPERT, whole, cut)


def test_the_exact_row_cut_is_untouched():
    """A cut WITHOUT pad (sum hits exact) must still take effect ahead of the new
    clause -- it may not reinterpret anything that already fit before."""
    whole = _piece(EXPERT, 512)
    cut = [_piece(EXPERT, 60), _piece(EXPERT, 226), _piece(EXPERT, 226)]
    axis, rows_full, _cols, widths, pad = xm._axis_of(EXPERT, whole, cut)
    assert axis == wx.ROWS and pad == 0 and rows_full == 512
    assert widths == (60, 226, 226)


def test_replica_still_wins_before_everything():
    """Identical shape on all ranks stays a replicate, not a pad-cut."""
    whole = _piece(EXPERT, 512)
    cut = [_piece(EXPERT, 512), _piece(EXPERT, 512), _piece(EXPERT, 512)]
    axis, _r, _c, _w, pad = xm._axis_of(EXPERT, whole, cut)
    assert axis == wx.REPLICATED and pad == 0


def test_the_convention_this_leans_on_still_exists():
    """The fix is only valid as long as `global_rows` carries the zero row.
    If it disappears, this test fails -- and the clause above with it."""
    import inspect

    from flliper.srt.layers.moe import expert_store as es

    src = inspect.getsource(es.global_rows)
    assert "local 0 is the zero pad expert" in src
    assert "lo + i - 1" in src or "int(lo) + e - 1" in src
    # and the semantics themselves, not just their comment
    assert es.global_rows([0, 1, 2], lo=10, pad=True) == {1: 10, 2: 11}
    assert es.global_rows([0, 1, 2], lo=10, pad=False) == {0: 10, 1: 11, 2: 12}
