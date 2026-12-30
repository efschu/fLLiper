"""#83: REPLICATED does not mean "every rank holds it".

THREE BOOTS at the same spot: fnFL2w3 (STALL 129,2 s), w7 (125,2 s), w8
(W29 on wake). P gathered on 9 lanes, D served 6; the three excess ones
were c1, c2 and p3.

The root stands in `_blocks_of` (weight_exchange.py): the REPLICATED branch
stood BEFORE the `dst_widths` branch and gave EVERY rank a full block --
so for every rank a `d_rank`, and from that (weight_exchange.py:1953
`for d_rank, d_blocks in enumerate(dst_blocks)`) one diagonal lane each
c{d_rank}. Under form A only the attention host holds the tensor; the
worker cards have nothing to place on their diagonal.

THAT IS WHY #80 (418e685ce4) HAD NO EFFECT: the fix there correctly sets the
zero widths into the manifest -- but this function never reached, for REPLICATED,
the line that reads it. A correct value that nobody reads
looks like a fix in the test.
"""

import pytest

from flliper.srt.pdflip import weight_exchange as wx


class _Layout:
    def __init__(self, n_ranks=3):
        self.n_ranks = n_ranks
        self.tp_size = n_ranks

    def ratios_for(self, family):
        return None


class _Geom:
    def __init__(self, dst_widths=None, units=384):
        self.shard_axis = wx.REPLICATED
        self.content_units = units
        self.dst_widths = dst_widths
        self.name = "model.layers.29.attn_hyper_connection.block_inject_weight.weight"
        self.family = None
        self.blocks = None
        self.shard_total = units
        self.groups = 1
        self.units = units


def _blocks(geom, is_dst=True, n_ranks=3):
    return wx._blocks_of(geom, _Layout(n_ranks), is_dst=is_dst)


def test_a_non_holder_gets_no_block():
    """The core: width 0 = no block = no d_rank = no lane."""
    out = _blocks(_Geom(dst_widths=(384, 0, 0)))
    assert len(out) == 3
    assert len(out[0]) == 1, "the attention host holds it"
    assert out[1] == [] and out[2] == [], \
        "the worker cards do NICHT hold it -- otherwise c1 and c2 arise"


def test_a_holder_carries_the_FULL_form_not_its_width():
    """With REPLICATED, each holder carries the whole shape. The width only says
    WHETHER it carries it -- reading it as a prefix sum (as in the
    sharded branch) would cut the tensor apart."""
    out = _blocks(_Geom(dst_widths=(384, 0, 0), units=384))
    assert out[0][0].size == 384
    assert out[0][0].global_start == 0


def test_two_holders_both_carry_everything():
    out = _blocks(_Geom(dst_widths=(384, 0, 384)))
    assert [len(b) for b in out] == [1, 0, 1]
    assert out[0][0].size == out[2][0].size == 384
    assert out[0][0].global_start == out[2][0].global_start == 0


def test_without_seeded_widths_nothing_changes():
    """Byte-identical to before, so a run without holder-shaft knowledge
    stays the same run."""
    out = _blocks(_Geom(dst_widths=None))
    assert [len(b) for b in out] == [1, 1, 1]
    assert all(b[0].size == 384 for b in out)


def test_the_source_side_is_untouched():
    """`is_dst=False` reads no target widths -- the source holds what it
    holds, regardless of who receives it."""
    out = _blocks(_Geom(dst_widths=(384, 0, 0)), is_dst=False)
    assert [len(b) for b in out] == [1, 1, 1]


def test_a_width_vector_of_the_wrong_length_is_refused():
    """Three ranks, two widths: which rank holds the third entry?
    Guessing would again be a lane nobody serves."""
    with pytest.raises(wx.PdFlipXchgPlanDisagree) as ei:
        _blocks(_Geom(dst_widths=(384, 0)))
    assert "W68" in str(ei.value)
