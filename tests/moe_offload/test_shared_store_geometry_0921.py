"""The ONE store geometry that both rank groups share.

The store is one file per (layer, attribute), shared between P and D.
Today each group computes its slot assignment from ITS OWN vectors: P
(tp1/pp3, #90 fallback [512]) arrives at 358 slots, D (183,137,168 with
0.006,0.564,0.467) at 332. Different assignments on the same bytes
are DATA LOSS, not memory loss -- D then writes into the rows
from which P reads after the wake.

The launcher is the only one that knows both configurations and therefore
prescribes a shared geometry.
"""

import os

import pytest

from flliper.srt.layers.moe import expert_store as es


@pytest.fixture(autouse=True)
def _clean_env():
    alt = os.environ.pop(es.STORE_GEOMETRY_ENV, None)
    yield
    if alt is not None:
        os.environ[es.STORE_GEOMETRY_ENV] = alt
    else:
        os.environ.pop(es.STORE_GEOMETRY_ENV, None)


def test_without_env_nothing_changes():
    assert es.shared_geometry() is None


def test_set_geometry_is_read():
    os.environ[es.STORE_GEOMETRY_ENV] = "183,137,168|0.006,0.564,0.467"
    assert es.shared_geometry() == ([183, 137, 168], [0.006, 0.564, 0.467])


def test_both_groups_compute_same_slot_count():
    """The purpose of the thing: ONE number, no matter who asks."""
    os.environ[es.STORE_GEOMETRY_ENV] = "183,137,168|0.006,0.564,0.467"
    rat, fr = es.shared_geometry()
    slots = es.slot_base_for_rank(rat, fr, len(rat))
    # What P would compute from ITS vectors -- the number that collides.
    p_alone = es.slot_base_for_rank([512], [0.30], 1)
    assert slots != p_alone, "The test would be pointless if both were equal anyway"
    assert slots == es.slot_base_for_rank(rat, fr, len(rat))


@pytest.mark.parametrize(
    "roh",
    [
        "",                       # not set
        "183,137,168",            # no separator
        "183,137|0.1,0.2,0.3",    # Lengths unequal
        "183,-4|0.1,0.2",         # negativer Bereich
        "183,137|0.1,1.7",        # fraction ausserhalb [0,1]
        "abc|0.1",                # unlesbar
    ],
)
def test_bad_input_gives_none_not_half_geometry(roh):
    """A wrong shared assignment would be worse than none at all:
    it looks like savings and is data loss."""
    os.environ[es.STORE_GEOMETRY_ENV] = roh
    assert es.shared_geometry() is None
