"""The expert card.

The tests record the two traps that cost boots on 22.09.,
and the one number that is measured at the metal (fnFL2w24/w30: 324 slots).
"""

import pytest

from flliper.srt.layers.moe import expert_map as em


RATIOS = [183, 137, 168]      # sums to 488, NOT 512
FR_PP = 0.367
FR_TP = [0.479, 0.319, 0.284]
TOTAL = 512


def test_ratios_are_scaled_not_taken_raw():
    """fnFL2w49 died at exactly 5 ids (183..187).

    I had taken the raw ratios as range boundaries (0..182,
    183..319, 320..487); the server scales to 512. The card must lead with
    the SERVER's boundaries, otherwise it describes a split that
    does not exist.
    """
    assert sum(RATIOS) == 488, "otherwise this test tests nothing"
    assert em.scaled_spans(RATIOS, TOTAL) == [192, 144, 176]
    assert em.bounds(em.scaled_spans(RATIOS, TOTAL)) == [0, 192, 336]
    assert sum(em.scaled_spans(RATIOS, TOTAL)) == TOTAL, (
        "no Id may disappear between two bands")


def test_slot_count_is_the_one_measured_on_metal():
    """fnFL2w24 and w30: 324 slots, 506,25 MiB per tensor, 36,71 GiB."""
    k = em.build(TOTAL, RATIOS, FR_PP, FR_TP)
    assert k["slots"] == 324


def test_store_holds_the_swap_not_the_union():
    """The union of all ever-cold ids would be 420 (512 minus the 92 that
    both phases share) -- 96 more slots, so ~11 GiB host RAM, that
    the swap does not require. Both phases hold 188 resident, so
    the store holds 324 at EVERY point in time.
    """
    k = em.build(TOTAL, RATIOS, FR_PP, FR_TP)
    res_p = {g for ids in k["phases"]["P"]["resident"] for g in ids}
    res_d = {g for ids in k["phases"]["D"]["resident"] for g in ids}
    assert len(res_p) == 188 and len(res_d) == 188
    union = TOTAL - len(res_p & res_d)
    assert union == 420, "the number that w49 has occupied"
    assert k["slots"] == 324 < union
    assert k["shared_resident"] == 92, "what stays on the cards"
    assert k["moves"] == 192, "96 out + 96 in, slot against slot"


@pytest.mark.parametrize("phase", ["P", "D"])
def test_each_id_is_resident_or_in_store(phase):
    """The condition on which #97 FAILED FOUR TIMES -- now a
    property of the card instead of an agreement between two computations."""
    k = em.build(TOTAL, RATIOS, FR_PP, FR_TP)
    res = {g for ids in k["phases"][phase]["resident"] for g in ids}
    cold_ids = {int(x) for x in k["phases"][phase]["slot_of"]}
    assert not (res & cold_ids), "no Id may be both"
    assert len(res | cold_ids) == TOTAL, "and none may be missing"


def test_slots_are_gap_and_collision_free():
    k = em.build(TOTAL, RATIOS, FR_PP, FR_TP)
    for phase in ("P", "D"):
        slots = sorted(int(v) for v in k["phases"][phase]["slot_of"].values())
        assert slots == list(range(len(slots))), (
            f"{phase}: Slots must be 0..n-1, gap- and duplicate-free")
        assert len(slots) <= k["slots"]


def test_map_checks_itself():
    k = em.build(TOTAL, RATIOS, FR_PP, FR_TP)
    assert em.refuse_if_inconsistent(k) is None


def test_broken_map_is_named_not_swallowed():
    """After the rebuild #97 can only come from a wrong CARD --
    then it must say so, with a number."""
    k = em.build(TOTAL, RATIOS, FR_PP, FR_TP)
    k["phases"]["P"]["slot_of"]["0"] = 0        # Id 0 is resident AND in the store
    reason = em.refuse_if_inconsistent(k)
    assert reason and "resident UND im Store" in reason


def test_slot_of_gives_none_for_residents():
    k = em.build(TOTAL, RATIOS, FR_PP, FR_TP)
    assert em.slot_of(k, "P", 0) is None, "Id 0 holds P on the card"
    assert em.slot_of(k, "P", 511) is not None, "Id 511 lies in the store"


def test_phase_of_separates_the_groups():
    assert em.phase_of("P") == "P" and em.phase_of("PP") == "P"
    assert em.phase_of("D") == "D" and em.phase_of("TP") == "D"


def test_fraction_zero_holds_nothing_one_holds_all():
    # TOTAL-1, not TOTAL. `resident_slot_count` has a
    # `max(1, ...)`, and that is not cosmetics -- `plan_load_time_staging`
    # at fraction 0.0 really computes R=1 and puts ONE expert on the
    # card (only `R >= E` switches the offload off entirely). The old
    # card formula wrote 0 and left the store file one slot too many
    # grow large. The card writes down what happens.
    k0 = em.build(TOTAL, RATIOS, 0.0, [0.0, 0.0, 0.0])
    assert k0["slots"] == TOTAL - 1, "an expert always stays on the card"
    k1 = em.build(TOTAL, RATIOS, 1.0, [1.0, 1.0, 1.0])
    assert k1["slots"] == 0, "fully resident means: no store"


# --------------------------------------------------------------------------
# THE SEAM. Writer -> File -> REAL reader.
# The reason this test exists: was a reader WITHOUT a writer,
# and this only surfaced after three dead boots. A test that only the
# data structure checks would never have shown this.
# --------------------------------------------------------------------------

def test_reader_reads_what_writer_writes(tmp_path):
    import json, os
    from flliper.srt.layers.moe import expert_store as es

    k = em.build(TOTAL, RATIOS, FR_PP, FR_TP)
    p = tmp_path / "expert_map.json"
    p.write_text(json.dumps(k))

    alt = os.environ.get(es.EXPERT_MAP_ENV)
    es._EXPERT_MAP_CACHE.clear()
    os.environ[es.EXPERT_MAP_ENV] = str(p)
    try:
        read_back = es.expert_map()
    finally:
        es._EXPERT_MAP_CACHE.clear()
        if alt is None:
            os.environ.pop(es.EXPERT_MAP_ENV, None)
        else:
            os.environ[es.EXPERT_MAP_ENV] = alt

    assert read_back is not None, "the reader discards what the writer writes"
    assert read_back["slots"] == 324
    assert em.slot_of(read_back, "P", 511) == em.slot_of(k, "P", 511)


def test_contradictory_map_is_discarded_not_used(tmp_path):
    """#91s rule, here for the card: better none than a wrong one --
    a wrong slot assignment is data loss, not memory loss."""
    import json, os
    from flliper.srt.layers.moe import expert_store as es

    k = em.build(TOTAL, RATIOS, FR_PP, FR_TP)
    k["phases"]["D"]["slot_of"]["0"] = 0     # Id 0 is resident on D
    p = tmp_path / "kaputt.json"
    p.write_text(json.dumps(k))

    alt = os.environ.get(es.EXPERT_MAP_ENV)
    es._EXPERT_MAP_CACHE.clear()
    os.environ[es.EXPERT_MAP_ENV] = str(p)
    try:
        assert es.expert_map() is None
    finally:
        es._EXPERT_MAP_CACHE.clear()
        if alt is None:
            os.environ.pop(es.EXPERT_MAP_ENV, None)
        else:
            os.environ[es.EXPERT_MAP_ENV] = alt


def test_without_env_no_map():
    import os
    from flliper.srt.layers.moe import expert_store as es

    alt = os.environ.pop(es.EXPERT_MAP_ENV, None)
    es._EXPERT_MAP_CACHE.clear()
    try:
        assert es.expert_map() is None, "without Env everything stays as before #107"
    finally:
        if alt is not None:
            os.environ[es.EXPERT_MAP_ENV] = alt


def test_writer_takes_vectors_from_extra_d():
    """The card results from the same flags that publishes --
    not from a second source that could diverge."""
    from flliper.srt.pdflip.launcher import _argv_vector

    extra_d = ('--rank-moe-ratio 183,137,168 '
               '--rank-moe-resident-fraction 0.479,0.319,0.284')
    assert _argv_vector(extra_d, "--rank-moe-ratio") == ["183", "137", "168"]
    k = em.build(TOTAL,
                 [int(x) for x in _argv_vector(extra_d, "--rank-moe-ratio")],
                 FR_PP,
                 [float(x) for x in
                  _argv_vector(extra_d, "--rank-moe-resident-fraction")])
    assert k["slots"] == 324 and k["bounds"] == [0, 192, 336]


def test_map_disables_other_paths_not_just_precedes():
    """fnFL2w50: my first version was a PREAMBLE, not a branch.

    It set `_index`/`_slots` from the card and let the rest of the
    function keep running -- `_global_only` was None, so it fell into
    `elif _ratios and _fracs`, recomputed everything, and died on
    `#91: 92 kalte Experten stehen im Hotset`. The test reads the
    branch itself, because that exact branch was the defect.
    """
    import inspect

    from flliper.srt.layers.moe import expert_offload as eo

    src = inspect.getsource(eo._expert_store_rows_for)
    i_card = src.index("if _expert_card is not None:")
    i_global = src.index("elif _global_only is not None:")
    i_ratios = src.index("elif _ratios and _fracs:")
    assert i_card < i_global < i_ratios, (
        "the card must be the FIRST branch, and the two old paths "
        "must be `elif` -- otherwise they compute past it next")

    between = src[i_card:i_global]
    assert "_global_only = None if _expert_card is not None" in between, (
        "without this line the old path reads shared_resident_ids() again")
