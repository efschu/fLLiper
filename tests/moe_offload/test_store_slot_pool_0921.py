"""The host store is a SLOT-POOL, not a
second copy of the model.


What matters is the NUMBER, not the identity: if at every
point in time R of N experts sit on the cards, the store never requires more than
N-R slots -- even if other experts keep being in it the whole time.

MEASURED today (fnFL2w5, fnFL2w7): the store holds all 512 experts, 59 GiB
on disk / 61,10 GiB shmem. shmem is not reclaimable and the biggest
item against the ~93-GiB ceiling (anon 23,40, file cache ~4,4). Residency per
DESIGN_FORM_A_0920.md: 301/512, reachable 357/512.

THIS TEST NAILS DOWN THE SIZE COMPUTATION. The indirection global_id ->
slot is the second part and NOT yet built; without it a
smaller file changes nothing, because `write_rows` takes the global id as the row index.
takes. The test says this explicitly, so that the half stretch is not
mistaken for the whole.
"""

import os

from flliper.srt.layers.moe import expert_store as es


def test_default_is_byte_identical_to_before(monkeypatch):
    """Without env everything stays as before: one slot per expert."""
    monkeypatch.delenv(es.SLOT_FRACTION_ENV, raising=False)
    assert es.slot_fraction() == 1.0
    assert es.slots_for(512) == 512
    assert es.slots_for(1) == 1


def test_the_measured_residency_gives_the_measured_saving(monkeypatch):
    """301 of 512 resident -> 41 % of the slots are enough."""
    monkeypatch.setenv(es.SLOT_FRACTION_ENV, "0.41")
    assert es.slots_for(512) == 210
    # 210/512 of 59 GiB is roughly 24 GiB -- the item at which w4 died.
    assert round(210 / 512 * 59) == 24


def test_nonsense_falls_back_to_all_slots(monkeypatch):
    """CONSERVATIVE: every unreadable value yields 1.0. An error in this
    direction costs host RAM; the other would leave an expert without a slot."""
    for bad in ("", "quatsch", "0", "-0.5", "1.5", "nan"):
        monkeypatch.setenv(es.SLOT_FRACTION_ENV, bad)
        assert es.slots_for(512) == 512, bad


def test_rounding_never_loses_a_slot(monkeypatch):
    """Rounded up: better one slot too many than one expert without a slot."""
    monkeypatch.setenv(es.SLOT_FRACTION_ENV, "0.5")
    assert es.slots_for(7) == 4        # 3.5 -> 4
    monkeypatch.setenv(es.SLOT_FRACTION_ENV, "0.01")
    assert es.slots_for(3) == 1        # nie 0


def test_open_store_takes_the_slot_count():
    """The parameter is there and is passed through -- without it the
    size computation would be a tool without a consumer."""
    import inspect

    sig = inspect.signature(es.open_store)
    assert "num_slots" in sig.parameters
    assert sig.parameters["num_slots"].default is None
    src = inspect.getsource(es.open_store)
    assert "slots_for(int(num_experts))" in src


def test_the_missing_half_is_named():
    """OPEN and recorded here: the indirection global_id -> slot. Without
    it, `write_rows` takes the global id as the row index, and a smaller
    file would write beside it."""
    import inspect

    src = inspect.getsource(es.write_rows)
    assert "global_rows" in src, (
        "write_rows still indexes over global_rows -- the Slot-Pool requires "
        "here the indirection, otherwise the smaller file is an error")


def test_only_cold_rows_reach_the_host():
    """#72 clarification (21.09.): at the write site TWO rules stood
    on top of each other -- "writes every row it loaded, residents included" and
    "Only the COLD rows go to the host". `build_plan` decides it:

        spill_ids = [e for e in range(E) if e not in resident_set]

    Only the non-residents. The outdated sentence is removed; this test
    holds the decision in place, so it does not drift back."""
    import inspect

    from flliper.srt.layers.moe import expert_offload as eo

    src = inspect.getsource(eo)
    assert "spill_ids = [e for e in range(E) if e not in resident_set]" in src
    assert "residents\n            # included" not in src, (
        "the stale set is back")


def test_the_store_is_big_because_of_reserved_slots_not_content():
    """And the conclusion that falls from it: the store is not large because
    residents would be written into it -- but because `open_store` creates
    the file over ALL global ids. That is exactly where the slot pool starts."""
    import inspect

    from flliper.srt.layers.moe import expert_store as es

    src = inspect.getsource(es.open_store)
    assert "slots_for(int(num_experts))" in src


def test_slot_rows_packs_the_cold_experts_without_gaps():
    """The indirection: 8 experts, 3 resident -> 5 slots, and the cold
    ids sit gaplessly on 0..4."""
    res, N = {1, 4, 6}, 8
    got = es.slot_rows([0, 2, 3, 5, 7], lo=0, pad=False,
                       resident_ids=res, num_experts=N)
    assert got == {0: 0, 2: 1, 3: 2, 5: 3, 7: 4}
    assert es.slots_for(N, len(got) / N) == 5


def test_every_rank_computes_the_same_slot_without_talking():
    """The core: the store is SHARED. Two ranks with disjoint local
    ids must compute the same slot for the same global id -- otherwise
    it would need a consensus across process boundaries."""
    res, N = {1, 4, 6}, 8
    a = es.slot_rows([0, 2], lo=0, pad=False, resident_ids=res, num_experts=N)
    b = es.slot_rows([2, 3], lo=0, pad=False, resident_ids=res, num_experts=N)
    assert a[2] == b[2] == 1


def test_a_resident_gets_no_slot():
    """Residents lie on the card and need no host slot. Should
    one arrive anyway, omitting it is the safe way out -- a missing row
    the reader fetches from the card, an overwritten one is data loss."""
    assert es.slot_rows([1], lo=0, pad=False,
                        resident_ids={1, 4, 6}, num_experts=8) == {}


def test_without_residency_knowledge_nothing_changes():
    """Byte-identical to today, if the caller knows no residency."""
    plain = es.global_rows([1, 2, 3], lo=10, pad=True)
    assert es.slot_rows([1, 2, 3], lo=10, pad=True) == plain


def test_the_pad_convention_survives():
    """The zero row of the expert shard stays excluded, even in the
    slot pool -- it has no row in either of the two worlds."""
    got = es.slot_rows([0, 1, 2], lo=0, pad=True,
                       resident_ids=set(), num_experts=4)
    assert 0 not in got and got == {1: 0, 2: 1}


def test_slot_base_matches_the_rigs_own_vectors():
    """The computation with this rig's numbers: --rank-moe-ratio 60,226,226
    (measured in fnFL2w7s command line) at 59 % residency."""
    R, F = [60, 226, 226], [0.59, 0.59, 0.59]
    assert es.slot_base_for_rank(R, F, 0) == 0
    assert es.slot_base_for_rank(R, F, 1) == 25      # 60 - round(60*0.59)
    assert es.slot_base_for_rank(R, F, 2) == 25 + 93
    total = sum(s - round(s * f) for s, f in zip(R, F))
    assert total == 211 and round(100 * total / sum(R)) == 41


def test_the_bases_never_overlap():
    """The core: two ranks must never share a slot. The base
    of the next rank must lie behind all slots of the previous one."""
    R, F = [60, 226, 226], [0.59, 0.30, 0.90]
    for r in range(len(R) - 1):
        cold_r = R[r] - round(R[r] * F[r])
        assert (es.slot_base_for_rank(R, F, r) + cold_r
                == es.slot_base_for_rank(R, F, r + 1))


def test_a_missing_fraction_reserves_the_whole_span():
    """CONSERVATIVE: if the entry is missing, fraction 0 applies -- full range considered
    cold. Too much slot costs host RAM; too little collides, and collision
    is data loss."""
    assert es.slot_base_for_rank([60, 226, 226], [], 2) == 286
    assert es.slot_base_for_rank([60, 226, 226], [1.0, "quatsch"], 2) == 226


def test_full_residency_needs_no_slots_at_all():
    """If it all lies on the cards, the store requires no slot -- the rule
     in its edge case."""
    assert es.slot_base_for_rank([60, 226, 226], [1.0, 1.0, 1.0], 2) == 0
