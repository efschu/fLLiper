"""A shadow holds nothing -- but it EXISTS.

fnFL2w38: the flip dies on all three D ranks with

    W106 PdFlipXchgWakeSourceGapRefused: group=D rank=0 tag=weights_draft
    expected_bytes=5593104384: weights_cpu_backup_armed()=False, the
    exchange's own join carries zero descriptors for it on this leg, AND
    the disk-reload fallback is undefined on this
    'compressed-tensors' checkpoint -- No third net exists for this tag

The draft CAN however go D2D, both phases hold it (measured, w38):

    D rank=0 card=0 region_tag=weights_draft pieces=34 bytes=4139515392
    P rank=2 card=2 region_tag=weights_draft pieces=34 bytes=4139515392

Different cards, identical bytes -- so BAR1 DMA, no host backup
and no disk reload. It fails solely because the join sees only ONE
card: the two expert workers are meta-shadows, and #76
(21.09., my own fix) makes them write NO manifest at all:

    PDFLIP-XCHG-MANIFEST-WRITE group=D rank=1 region_tag=weights_draft
      shadow_pieces=19 of 19 dropped -- meta tensors hold no bytes and
      are not published as holders (#76)
    PDFLIP-XCHG-MANIFEST-WRITE group=D rank=1 pieces=0
      reason=all-meta-shadow -- no manifest written

#76 was correct (a shadow carries the UNREPACKED shape and contradicts
the host), but went too far: "holds nothing" became "does not exist".
The join then counts `len(tp)==1`, `refuse_diagonal_layout` throws W68,
and the tag gets zero descriptors.

An empty manifest says both at once: the rank IS there, and it holds
NOTHING -- so width 0, which is exactly what the holder-card reads.
"""

import pytest

from flliper.srt.pdflip import xchg_manifest as xm


def _piece(name, rows=4096, cols=1024):
    return xm.ManifestPiece(param_name=name, tensor_class="LinearBase",
                            rows_full=rows, cols_full=cols, itemsize=2,
                            tag="weights_draft", nbytes=rows * cols * 2)


def _man(group, rank, card, pieces):
    return xm.RankManifest(group=group, rank=rank, card=card,
                           region_tag="weights_draft",
                           boot_token="t", pieces=tuple(pieces))


NAME = "model.layers.0.mtp.fc.weight"


def test_empty_manifest_keeps_rank_in_join():
    """THE CASE THAT KILLED w38: only rank 0 holds the draft."""
    mans = [
        _man("D", 0, 0, [_piece(NAME)]),   # der Halter
        _man("D", 1, 1, []),               # shadow: there, holds nothing
        _man("D", 2, 2, []),               # Schatten
        _man("P", 2, 2, [_piece(NAME)]),   # P holds it on card 2
    ]
    join = xm.join_manifests(mans, pp_group="P", tp_group="D")
    assert len(join.cards) == 3, (
        "three ranks, three cards -- with only one card, holds "
        "refuse_diagonal_layout the swap for the PP shape and throws W68")
    t = next(t for t in join.tensors if t.param_name == NAME)
    assert t.tp_widths[0] > 0, "Rank 0 holds the tensor"
    assert t.tp_widths[1] == 0 and t.tp_widths[2] == 0, (
        "the shadows hold NICHTS -- width 0, not 'missing'")


def test_without_shadows_join_sees_one_card():
    """The crosscheck: this is exactly what it looks like today, and exactly this breaks."""
    mans = [
        _man("D", 0, 0, [_piece(NAME)]),
        _man("P", 2, 2, [_piece(NAME)]),
    ]
    join = xm.join_manifests(mans, pp_group="P", tp_group="D")
    assert len(join.cards) == 1, (
        "without the shadow manifests, one card remains -- that is "
        "the w38 state, and it leads into refuse_diagonal_layout")


def test_leg_filter_keeps_the_shadow():
    """fnFL2w40: Alone was INEFFECTIVE.

    w40 wrote the three manifests correctly (`pieces=0 bytes=0`, file there),
    and the join reported `tp_size=1` ANYWAY. Reason: `leg_plan_from_join`
    filters a level later `[m for m in narrowed if m.pieces]` and threw
    the empty shadows away again -- a guard behind the very thing it was
    supposed to secure.

    The filter must separate two cases: a manifest whose pieces the
    REGIONSFILTER removed (out), and one that ALREADY ARRIVED EMPTY
    (stays, as a width-0 holder).
    """
    from flliper.srt.pdflip import xchg_manifest as xm
    # Rebuild of the filter row: three D manifests, two of them arrived empty
    original = [_man("D", 0, 0, [_piece(NAME)]),
                _man("D", 1, 1, []),
                _man("D", 2, 2, [])]
    # `narrowed` is derived from `original`; here unchanged, because all pieces
    # belong to the region
    narrowed = list(original)
    empty = {(str(m.group), int(m.rank)) for m in original if not m.pieces}
    kept = [m for m in narrowed
            if m.pieces or (str(m.group), int(m.rank)) in empty]
    assert len(kept) == 3, (
        "all three ranks must survive the filter -- otherwise the "
        "Join one card and refuse_diagonal_layout throws W68 (w40)")
    assert sum(1 for m in kept if m.pieces) == 1, "only Rank 0 holds pieces"


# --------------------------------------------------------------------------
# (fnFL2w41): THE THIRD GUARD ON THE SAME CHAIN
#
# w41 proved that the join builds the draft plan CORRECTLY:
#
#     TP0  PDFLIP-XCHG-PLAN dir=d2h waves=1 descs=34 coalesced=34
#
# and refused anyway on both shadow ranks:
#
#     TP1/TP2  join-no-descriptors-for-rank -- "the joined plan has 34
#              descriptors and none with src_rank=2"
#
# 4x in the D log, the flip stood at 127,8 s in `gathered-legs`, then the
# Watchdog P. The rule itself is correct: a rank that holds bytes
# SHOULD and none moved is a silent loss. But a shadow holds
# per definition nothing -- for it "no descriptors" is the correct
# distribution, not its absence. Its own empty manifest says so.
# --------------------------------------------------------------------------

def _leg(rank, mans):
    return xm.leg_plan_from_join(hook="source", group="D", rank=rank,
                                 manifests=mans, region_tag="weights_draft")


def _three_ranks():
    return [_man("D", 0, 0, [_piece(NAME)]),
            _man("D", 1, 1, []),
            _man("D", 2, 2, []),
            _man("P", 2, 2, [_piece(NAME)])]


def test_holder_gets_its_descriptors():
    leg, refusal = _leg(0, _three_ranks())
    assert refusal == "", refusal
    assert len(leg.descs) == 1, "Rank 0 holds the draft and moves it"


@pytest.mark.parametrize("rank", [1, 2])
def test_shadow_gets_empty_instead_of_refusing(rank):
    """THE CASE THAT KILLED w41."""
    leg, refusal = _leg(rank, _three_ranks())
    assert refusal == "", (
        f"Rank {rank} publishes an EMPTY manifest -- it holds nothing, "
        f"so zero descriptors is the correct answer: {refusal}")
    assert leg is not None and len(leg.descs) == 0
    assert leg.card == rank, "the LegPlan still belongs to this rank"


def test_rank_without_manifest_still_refuses():
    """THE CROSSCHECK: the fix must not abolish the rule.

    Whoever published no manifest at all has CLAIMED nothing -- for them
    "no descriptors" remains a silent loss, not a shadow.
    """
    leg, refusal = _leg(7, _three_ranks())
    assert leg is None
    assert "no-descriptors-for-rank" in refusal
