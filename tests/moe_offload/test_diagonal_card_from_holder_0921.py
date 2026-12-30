"""(fnFL2w8, 21.09.): the diagonal lane comes from the HOLDER SHAFT, not
from myself.

Three boots died at the same spot (w3 STALL 129,2 s, w7 125,2 s,
w8 W29 on wake), and the root were two defaults that cover the same gap:

    group_descs_by_pair:2064   pair_of(getattr(d,"src_rank",-1),
                                       getattr(d,"dst_rank",-1))
    weight_updater.py:5712     card=int(getattr(group[0],"dst_rank", device))

If ``dst_rank`` is missing, the descriptor first falls into the diagonal group and
then gets MY card. MEASURED at fnFL2w8: P collected on 9 lanes, D
served 6; the three excess ones (c1, c2, p3) were exactly the diagonals
of the cards on which the collecting PP stages themselves sit.

Under symmetric layouts this never shows -- there, one's own card is the
target card. Under form A the attention host holds everything, and the workers have
nothing to place on their diagonal.
"""

import pytest

from flliper.srt.managers.scheduler_components.weight_updater import (
    _diagonal_card_of,
)


class _Desc:
    def __init__(self, dst_rank=None, name="model.layers.29.x.weight"):
        if dst_rank is not None:
            self.dst_rank = dst_rank
        self.name = name


def test_the_holder_decides_not_me():
    """The tensor is on card 0, I sit on card 1 -- c0, not c1."""
    assert _diagonal_card_of([_Desc(dst_rank=0)], device=1, phase="collect") == 0


def test_a_descriptor_without_a_holder_is_refused(capsys):
    """The core of #82: better refuse loudly than quietly take my card.

    A flip on the wrong lane dies anyway -- only 120 s later and
    without saying why.
    """
    with pytest.raises(RuntimeError) as ei:
        _diagonal_card_of([_Desc()], device=1, phase="collect")
    msg = str(ei.value)
    assert "W82" in msg
    assert "dst_rank" in msg
    assert "model.layers.29.x.weight" in msg, "the rejection names the tensor"
    assert "c1/c2/p3" in msg, "and the measured case that forced it"


def test_the_refusal_names_the_card_it_would_have_taken():
    with pytest.raises(RuntimeError) as ei:
        _diagonal_card_of([_Desc()], device=2, phase="deposit")
    assert "(2)" in str(ei.value)
    assert "phase=deposit" in str(ei.value)


def test_an_empty_group_is_refused_too():
    """No descriptor, no ownership -- and especially no reason
    to guess my own card."""
    with pytest.raises(RuntimeError):
        _diagonal_card_of([], device=0, phase="collect")


def test_card_zero_is_a_card_not_a_falsy_value():
    """Card 0 is the 5090 on this rig and carries ALL under form A --
    an `or` default would have bent it back into its own card."""
    assert _diagonal_card_of([_Desc(dst_rank=0)], device=2, phase="c") == 0
