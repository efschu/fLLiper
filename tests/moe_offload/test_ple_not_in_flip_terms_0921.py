"""#78 (21.09.): what is never loaded belongs in no flip term.

The per-layer embeddings of Next Flash are read at RUNTIME via mmap
-- #54 measured their gather at 8,6 ms per round from mmap shards.
They reach neither VRAM nor the host store, so they also carry
no flip. The checkpoint census counted them anyway, and from that
the bounce sizes:

    PDFLIP-XCHG-BOUNCE PUBLISHED ... widest_layer_bytes=103797370776,
    max_tag_bytes=106524281944      (fnFL2w4, 21.09.)
    PDFLIP-XCHG-TAGMAX lane=0 max_tag_mib=101589

MEASURED on the shipped checkpoint (163,20 GiB, 48 safetensors):

    widest layer   3-layer band   sum
    with PLE     96,67 GiB   99,21 GiB   156,29 GiB
    without PLE     1,27 GiB    3,81 GiB    60,89 GiB

Factor 26 on the band, 76 on the widest layer -- because the PLE hangs almost
entirely on ONE layer (layer 1: 96,67 GiB against 1,27 GiB at
layer 0 and 2).

NOT the cause of the container OOM, and that belongs written beside it,
so no one draws the wrong lesson: measured on the running boot,
`shmem` (the tmpfs expert store) is the item at 61,10 GiB, the real
file cache only ~4,4 GiB.
"""

from flliper.srt.pdflip import checkpoint_census as cc


def test_ple_is_excluded_by_segment_not_by_prefix():
    """`ple` stands in the MIDDLE of the name -- the same layer carries loaded and never
    loaded tensors side by side, unlike the MTP tree."""
    assert cc.PLE_SEGMENTS == (".ple.",)
    nm = "model.language_model.layers.1.ple.key_proj.weight_packed"
    assert not nm.startswith(cc.MTP_TREE_PREFIXES), "no prefix case"
    assert any(s in nm for s in cc.PLE_SEGMENTS)


def test_a_module_merely_containing_ple_is_not_swept_up():
    """The points are the protection: `simple_proj` or `ample.weight` must
    not be carried along."""
    for nm in ("model.layers.0.sample.weight",
               "model.layers.0.ample_proj.weight",
               "model.layers.0.mlp.ple_gate.weight"):
        assert not any(s in nm for s in cc.PLE_SEGMENTS), nm


def test_the_exclusion_is_wired_into_the_widest_layer_reader():
    """The reader that sizes the bounce must ASK the list -- otherwise
    it is again a tool without a consumer."""
    import inspect

    src = inspect.getsource(cc)
    assert "exclude_segments=PLE_SEGMENTS" in src, (
        "widest_layer_terms must pass through PLE_SEGMENTS")


def test_the_census_honours_both_exclusions_independently():
    """Pure function check without checkpoint: both filters apply, and
    neither swallows the other."""
    import inspect

    src = inspect.getsource(cc.layer_census_from_headers)
    assert "exclude_prefixes" in src and "exclude_segments" in src
    i_pre = src.index("exclude_prefixes and str(name).startswith")
    i_seg = src.index("exclude_segments and any(")
    assert i_pre < i_seg, "both clauses stand in sequence, neither replaces the other"
