"""Group P (tp1/pp3) gets NO ``--rank-moe-ratio`` -- the server
refuses the flag without ``--rank-tp-ratio``. Without a vector the
slot pool fell through for exactly that group that FILLS the store.

Measured fnFL2w16: the store file stayed at 512 slots (800,0 MiB) for
EACH residency fraction (0.30, 0.55, 0.90), because `_rank_moe_ratio_vector`
returned None and the block in `_expert_store_rows_for` was skipped.
"""

from flliper.srt.layers.moe import expert_offload as eo


def test_p_without_ratio_gets_trivial_vector():
    """One rank holds all experts -- that is not an assumption, but the
    definition of tp_size==1. BEFORE the fix this was None."""

    class LayerP:
        moe_ratio = None
        num_experts = 512

    assert eo._rank_moe_ratio_vector(LayerP()) == [512]


def test_set_vector_stays_unchanged():
    """Group D runs --rank-moe-ratio 183,137,168 (fnFA22-Bestform)."""

    class LayerD:
        moe_ratio = [183, 137, 168]
        num_experts = 183

    assert eo._rank_moe_ratio_vector(LayerD()) == [183, 137, 168]


def test_without_expert_count_no_guess():
    """No vector AND no expert number -> None. A default on a
    compute path would be a number that means nothing and still counts."""

    class LayerLeer:
        moe_ratio = None

    assert eo._rank_moe_ratio_vector(LayerLeer()) is None
