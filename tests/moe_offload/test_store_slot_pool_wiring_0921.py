"""#72, the wiring: the store holds slots for the COLD ones, not for
all experts --

`test_store_slot_pool_0921.py` nails down the computation (slots_for,
slot_base_for_rank, slot_rows). This test nails down the SPOT where it
takes effect: `_expert_store_rows_for`. Three properties, each born
from an error that the first version of the wiring really had:

1. THE FILE SIZE IS THE SAME ON EVERY RANK. The store is ONE file per
   layer/attribute; whoever opens it first creates it. `_base + meine` would have
   let rank 0 create a file with 25 slots, into which rank 2 writes at slot
   118 -- a writer past the end of the file.
2. THE RANGES OF TWO RANKS DO NOT OVERLAP. Collision in the shared store
   is data loss, not memory loss.
3. MORE COLD ONES THAN RESERVED -> THE OLD, FULL STORE. The safe way out.
"""

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.layers.moe import expert_offload as eo
from flliper.srt.layers.moe import expert_store as es


class _Layer:
    """The little that `_expert_store_rows_for` really reads."""

    def __init__(self, rank, lo, span, num_experts=512, ratios=(60, 226, 226)):
        self.layer_id = 0
        self.num_experts = num_experts
        self.num_local_experts = span
        self._expert_shard_generic = True
        self._gguf_expert_range = (lo, lo + span)
        self.moe_tp_rank = rank
        self.moe_ratio = list(ratios)


class _Plan:
    def __init__(self, spill_ids):
        self.spill_ids = list(spill_ids)


RATIOS = (60, 226, 226)
LO = {0: 0, 1: 60, 2: 286}


def _cold_plan(rank, n_cold):
    """`n_cold` cold experts of this rank, as LOCAL ids with pad offset.

    `pad=True`: local 0 is the null pad expert, local i>=1 is global
    ``lo + i - 1``. The residents here are the FIRST of the range -- which
    ones exactly does not matter for the slot computation, the order makes it unambiguous.
    """
    span = RATIOS[rank]
    first_cold = span - n_cold
    return _Plan([i + 1 for i in range(first_cold, span)])


def _rows_for(monkeypatch, tmpdir, rank, n_cold, fraction="0.41",
              resident_vec="0.59,0.59,0.59"):
    monkeypatch.setenv(es.STORE_DIR_ENV, str(tmpdir))
    monkeypatch.setenv(es.SLOT_FRACTION_ENV, fraction)
    monkeypatch.setenv("FLLIPER_MOE_RESIDENT_EXPERT_FRACTION", resident_vec)
    layer = _Layer(rank, LO[rank], RATIOS[rank])
    return eo._expert_store_rows_for(layer, _cold_plan(rank, n_cold))


def test_every_rank_sizes_the_file_the_same(monkeypatch, tmp_path):
    """Otherwise the first opener sets it up too small."""
    sizes = {r: _rows_for(monkeypatch, tmp_path, r, 10)[3] for r in (0, 1, 2)}
    assert len(set(sizes.values())) == 1, sizes
    # 60-35 + 226-133 + 226-133 = 25 + 93 + 93 = 211 (measured on the rig vector)
    assert sizes[0] == 211


def test_rank_slot_ranges_do_not_overlap(monkeypatch, tmp_path):
    used = {}
    for rank in (0, 1, 2):
        _, _, _, n_slots, index, _ = _rows_for(monkeypatch, tmp_path, rank, 20)
        for slot in index.values():
            assert 0 <= slot < n_slots, (rank, slot, n_slots)
            assert slot not in used, f"rank {rank} collides with rank {used[slot]} on slot {slot}"
            used[slot] = rank
    assert len(used) == 60


def test_slots_are_packed_from_the_rank_base(monkeypatch, tmp_path):
    """Gapless from one's own base -- that is the whole saving."""
    _, _, _, _, index, _ = _rows_for(monkeypatch, tmp_path, 2, 5)
    # Basis Rang 2 = 25 + 93 = 118
    assert sorted(index.values()) == [118, 119, 120, 121, 122]


def test_more_cold_than_reserved_falls_back_to_the_full_store(monkeypatch, tmp_path):
    """The safe exit: better to lose host RAM than rows."""
    # Rank 0 reserves 25 slots; here 40 experts are cold.
    _, _, _, n_slots, index, _ = _rows_for(monkeypatch, tmp_path, 0, 40)
    assert n_slots == 512, "the file must have a slot per expert again"
    # and the index is again the global id
    assert sorted(index.values()) == list(range(20, 60))


def test_without_the_env_nothing_changes(monkeypatch, tmp_path):
    """Byte-identical to before #72 -- the precondition for a boot
    without the variable being the same boot."""
    _, _, _, n_slots, index, _ = _rows_for(monkeypatch, tmp_path, 2, 5,
                                           fraction="")
    assert n_slots == 512
    assert sorted(index.values()) == [507, 508, 509, 510, 511]


def test_a_scalar_resident_fraction_broadcasts(monkeypatch, tmp_path):
    """A scalar applies for EVERY rank -- and that is exactly what the base requires.

    The test was first called "is not enough" and was thus wrong: a scalar
    does say something about the other ranks, namely the same number.
    The only thing that matters is that the LENGTH fits the ratios -- otherwise
    a rank falls back to fraction 0.0 (its whole range counts as cold) and
    the sum would be 477 instead of 211. That was real: without `tp_size`,
    `resident_fraction_vector` returned a vector of ones, because the
    TP size is unknown outside the initialized process.
    """
    _, _, _, n_slots, index, _ = _rows_for(monkeypatch, tmp_path, 1, 10,
                                           resident_vec="0.59")
    assert n_slots == 211
    # Basis Rang 1 = 25
    assert sorted(index.values()) == list(range(25, 35))


def test_a_short_fraction_vector_does_not_silently_shift_a_rank(monkeypatch, tmp_path):
    """Two entries for three ranks: the third would have fraction 0.0, its
    whole range would count as cold, and the file would be larger instead of
    smaller. The intended reader refuses that (ambiguous length),
    so it stays with the full store -- the safe exit."""
    _, _, _, n_slots, _, _ = _rows_for(monkeypatch, tmp_path, 1, 10,
                                       resident_vec="0.59,0.59")
    assert n_slots == 512


def test_a_group_without_moe_ratios_does_not_crash(monkeypatch, tmp_path):
    """fnFL2w10: EXACTLY HERE group P died, before it became READY.

    `_fracs = _rank_resident_fraction_vector(layer, len(_ratios))` stood BEFORE
    the check `if _ratios and _fracs` -- and P runs without
    `--rank-moe-ratio` (only D sets 60,226,226). So len(None) ->
    TypeError in the load path, in the middle of process_weights_after_loading.

    This only became visible when the slot pool was switched ON for the
    first time: without FLLIPER_MOE_EXPERT_STORE_SLOT_FRACTION
    `slot_fraction() < 1.0` is false and the whole block is unreachable. A
    feature that never ran also never showed that it breaks -- which is why
    this test stands here and not just the green path beside it.
    """
    monkeypatch.setenv(es.STORE_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(es.SLOT_FRACTION_ENV, "0.82")
    monkeypatch.setenv("FLLIPER_MOE_RESIDENT_EXPERT_FRACTION", "0.12,0.3,0.3")
    layer = _Layer(0, 0, 171, num_experts=512, ratios=())
    layer.moe_ratio = None          # genau P's Fall
    _, _, _, n_slots, index, _ = eo._expert_store_rows_for(layer, _Plan([1, 2, 3]))
    assert n_slots == 512, "without Ratios it stays with the full store"
    assert sorted(index.values()) == [0, 1, 2]
