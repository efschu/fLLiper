"""#76 (21.09.): a meta-shadow holds nothing, so it publishes nothing --
and whoever does not own a region is no missing holder.

fnFL2w2 reached the first flip and died at the wake with

    W68 PdFlipXchgPlanDisagree: model.layers.0.mlp.experts.w13_weight_packed:
    the PP side holds (81920, 2560) and the TP rows hold
    [(81920, 2560), (163840, 1280), (163840, 1280)]

Both shapes carry THE SAME 838.860.800 bytes. The explanation stands in the
boot log of the same boot: under shape A the expert workers are
draft SHADOWS ("rank 1 is a draft SHADOW (meta-device draft, no draft
weights/KV/graphs)"), and the census confirms it with
`weights_draft mib=0.0`. A meta tensor never passes through
`process_weights_after_loading`, so it carries the UNREPACKED shape -- and
the manifest nonetheless published it as holder of 2,54 GiB.

Both halves belong together: if you take only the shadows out of the
manifest, W68 tips into W74 (measured offline on the real manifests:
1603 of 1853). Because up to here the join demanded that EVERY TP rank hold
EVERY tensor -- which under shape A never holds, where the attention host
carries all dense weights alone.
"""

import pytest

from flliper.srt.pdflip import xchg_manifest as xm
from flliper.srt.pdflip import weight_exchange as wx


class _FakeTensor:
    def __init__(self, kind):
        self.device = type("D", (), {"type": kind})()


def test_a_meta_tensor_is_not_a_holder():
    from flliper.srt.pdflip.weight_exchange import _tensor_is_meta

    assert _tensor_is_meta(_FakeTensor("meta")) is True
    assert _tensor_is_meta(_FakeTensor("cuda")) is False
    assert _tensor_is_meta(_FakeTensor("cpu")) is False


def test_what_it_cannot_read_stays_in_the_manifest():
    """The direction of error: a tensor that this test cannot read
    stays inside. Dropping it would silently narrow the exchange;
    keeping it shows up in the join at the latest."""
    from flliper.srt.pdflip.weight_exchange import _tensor_is_meta

    assert _tensor_is_meta(object()) is False
    assert _tensor_is_meta(None) is False


def _piece(name, rows, cols, tag="weights_0", item=4):
    return xm.ManifestPiece(
        param_name=name, tensor_class="CompressedTensorsWNA16MoE",
        rows_full=int(rows), cols_full=int(cols), itemsize=int(item),
        tag=tag, nbytes=int(rows) * int(cols) * int(item),
    )


def _man(group, rank, pieces, region="weights"):
    return xm.RankManifest(
        group=group, rank=rank, card=rank, region_tag=region,
        boot_token="t", pieces=tuple(pieces), tp_rank=rank, pp_rank=0,
    )


DENSE = "model.layers.0.self_attn.qkv_proj.weight_packed"
DRAFT = "model.layers.0.mlp.experts.w13_weight_packed"


def test_form_a_dense_lives_on_the_host_alone_and_still_joins():
    """The measured Form-A case: only D-rank 0 holds the dense weight, the
    expert workers carry HostOnlyModule placeholders there."""
    pp = [_man("P", 0, [_piece(DENSE, 100, 8)])]
    tp = [
        _man("D", 0, [_piece(DENSE, 100, 8), _piece("x.norm.weight", 1, 8)]),
        _man("D", 1, [_piece("x.norm.weight", 1, 8)]),
        _man("D", 2, [_piece("x.norm.weight", 1, 8)]),
    ]
    j = xm.join_manifests(pp + tp)
    got = {t.param_name: t for t in j.tensors}
    assert DENSE in got, "the solo holder must be planned, not refused"
    t = got[DENSE]
    assert t.shard_axis == wx.REPLICATED
    # The width vector stays in RANK ORDER: whoever holds nothing holds zero.
    assert len(t.tp_widths) == 3 and t.tp_widths[1] == 0 and t.tp_widths[2] == 0


def test_a_missing_piece_of_a_REAL_CUT_is_still_refused():
    """The danger direction that must remain: if a rank is missing its piece
    of a real cut, a plan would shift every shard boundary over the
    remaining ranks. That stays unsourced."""
    pp = [_man("P", 0, [_piece(DENSE, 300, 8)])]
    tp = [
        _man("D", 0, [_piece(DENSE, 100, 8)]),
        _man("D", 1, [_piece(DENSE, 100, 8)]),   # rank 2 is missing its third
        _man("D", 2, [_piece("x.norm.weight", 1, 8)]),
    ]
    with pytest.raises(wx.PdFlipXchgSourceMissing):
        xm.join_manifests(pp + tp)


def test_a_region_no_rank_but_one_leads_is_not_a_gap():
    """The draft region after the shadow cut: only D-rank 0 runs it
    at all. That is not a gap, but the role distribution."""
    dtag = wx.GPU_MEMORY_TYPE_WEIGHTS_DRAFT
    pp = [_man("P", 2, [_piece(DRAFT, 81920, 2560, tag=dtag)], region=dtag),
          _man("P", 0, [_piece(DENSE, 10, 8)]),
          _man("P", 1, [_piece("y.norm.weight", 1, 8)])]
    tp = [
        _man("D", 0, [_piece(DENSE, 10, 8), _piece("y.norm.weight", 1, 8)]),
        _man("D", 1, [_piece("y.norm.weight", 1, 8)]),
        _man("D", 2, [_piece("y.norm.weight", 1, 8)]),
        _man("D", 0, [_piece(DRAFT, 81920, 2560, tag=dtag)], region=dtag),
    ]
    j = xm.join_manifests(pp + tp)
    assert DRAFT in {t.param_name for t in j.tensors}


def test_the_measured_shadow_shapes_no_longer_meet_in_the_join():
    """The boot's numbers: had the shadow published, the two forms would
    stand side by side again. This test holds fast that exactly
    this pairing IS a discord -- the fix eliminates the discord by
    the shadow never becoming a holder in the first place, not by explaining it away."""
    whole = _piece(DRAFT, 81920, 2560)
    cut = [_piece(DRAFT, 81920, 2560), _piece(DRAFT, 163840, 1280),
           _piece(DRAFT, 163840, 1280)]
    with pytest.raises(wx.PdFlipXchgPlanDisagree):
        xm._axis_of(DRAFT, whole, cut)
