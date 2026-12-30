"""The card counts ALL cards -- and is really published.

"""
import json
import pytest
from flliper.srt.layers.moe import expert_map as em

W128 = dict(total=512, ratios=[183, 137, 168],
            fr_pp=[0.377, 0.700, 0.442], fr_tp=[0.006, 0.545, 0.449])


def test_checker_accepts_the_measured_form():
    """BEFORE RED: 'Phase P: 165 Ids are resident AND in the store'.

    `build` forms kalt_p as "what AT LEAST ONE stage does not hold",
    the checker read the UNION -- two sides of a seam asking
    different questions. The card was rejected and the run fell back to the
    global set.
    """
    assert em.refuse_if_inconsistent(em.build(**W128)) is None


def test_other_ranks_count_too():
    k = em.build(**W128)
    res_d = k["phases"]["D"]["resident"]
    # the card now counts like the rank (ceil instead of round). Rank 0
    # holds at FR_D 0.006 over 192 experts TWO, not one -- the old one
    # Card formula wrote 1 and thereby explained a resident id for
    # cold. That is the number from task #79, here at the source.
    assert [len(x) for x in res_d] == [2, 79, 80], "the 3080s hold 79+80"
    # Without card, on average across all stages/ranks exactly ONE id stays -> 511
    # Store slots. With card there are fewer, because 79+80 count along.
    assert k["slots"] < 511, f"slots={k['slots']} -- the card saves nothing"
    # 3 slots fewer than before: more resident means less cold.
    assert k["slots"] == 351


def test_mutant_contradictory_map_still_discarded():
    """The checker must not simply wave everything through."""
    k = em.build(**W128)
    k["phases"]["D"]["slot_of"][str(k["phases"]["D"]["resident"][1][0])] = 0
    assert em.refuse_if_inconsistent(k) is not None


def test_mutant_slot_past_end_of_file():
    k = em.build(**W128)
    k["slots"] = 3
    assert "behind the end" in (em.refuse_if_inconsistent(k) or "")


def test_build_env_publishes_map_to_both_groups():
    from flliper.srt.pdflip.launcher import build_env
    kw = dict(tree="/t", venv="/v", cvd="0,1,2", store_dir="/s",
              debug_hold=False, tag="t1")
    for grp in ("P", "D"):
        env = build_env(group=grp, expert_map_path="/ev/expert_map_t1.json", **kw)
        assert env["FLLIPER_MOE_EXPERT_MAP"] == "/ev/expert_map_t1.json", grp
    # Without path NO key -- an empty value would be a reader without
    # content, and `expert_map()` would read it as "not set".
    assert "FLLIPER_MOE_EXPERT_MAP" not in build_env(group="P", **kw)


def test_publish_writes_file_and_reader_finds_it(tmp_path, monkeypatch):
    """The whole seam: launcher writes -> expert_store reads."""
    from flliper.srt.pdflip import launcher as L
    from flliper.srt.layers.moe import expert_store as es

    class NS:
        extra_d = ('--rank-moe-ratio 183,137,168 '
                   '--rank-moe-resident-fraction 0.006,0.545,0.449')
        extra_p = ""
        pp_cut_expert_device_fraction = "0.377,0.700,0.442"
        tag = "t1"
    row_list = []
    from flliper.srt.planner import pp_cut as _pc
    monkeypatch.setattr(_pc, "checkpoint_weight_terms",
                        lambda m: type("T", (), {"num_experts": 512})())
    file_path = L.publish_expert_map(NS(), "/modell", str(tmp_path), row_list.append)
    assert file_path and json.load(open(file_path))["slots"] == 351
    assert any("#107 EXPERTEN-KARTE" in z and "351 Store-Plaetze" in z
               for z in row_list), row_list

    es._EXPERT_MAP_CACHE.clear()
    monkeypatch.setenv("FLLIPER_MOE_EXPERT_MAP", file_path)
    emap = es.expert_map()
    assert emap is not None, "the reader does not find the file"
    assert em.slot_of(emap, "D", 200) is None, "Id 200 is resident on D-rank 1"
    assert em.slot_of(emap, "D", 500) is not None, "no one holds Id 500"


def test_publish_writes_nothing_without_vectors(tmp_path):
    from flliper.srt.pdflip import launcher as L

    class NS:
        extra_d = ""
        extra_p = ""
        pp_cut_expert_device_fraction = ""
        tag = "t1"
    row_list = []
    assert L.publish_expert_map(NS(), "/m", str(tmp_path), row_list.append) == ""
    assert any("ENTFAELLT" in z for z in row_list)


def test_join_verdict_catches_w132_form():
    """the reason w130/w131/w132 died on wake."""
    k = em.build(**W128)
    row_list = em.join_verdict(k)
    assert len(row_list) == 3, "all three PP stages do not fit D"
    assert "P haelt 194 Experten, D haelt 161, gemeinsam 4" in row_list[0]


def test_equal_count_is_not_enough():
    """Path A (uniform FR_P) does NICHT resolve it -- the ids remain different."""
    # shifts the D union to 161, so FR_P must move with it:
    # 0.314 is the uniform f with resident_slot_count(512, f) == 161. Without
    # the test no longer checks that "same COUNT, different ids".
    k = em.build(total=512, ratios=[183, 137, 168],
                 fr_pp=[0.314] * 3, fr_tp=[0.006, 0.545, 0.449])
    row_list = em.join_verdict(k)
    assert len(row_list) == 3
    assert "P haelt 161 Experten, D haelt 161, gemeinsam 2" in row_list[0]


def test_identical_sets_are_joinable():
    """The only form that the swap accepts."""
    k = em.build(total=512, ratios=[183, 137, 168],
                 fr_pp=[1.0] * 3, fr_tp=[1.0, 1.0, 1.0])
    assert em.join_verdict(k) == [], em.join_verdict(k)


def test_mirror_makes_form_joinable():
    """P mirrors D's choice -- the only shape the swap can do."""
    k = em.build(**W128, mirror=True)
    assert em.join_verdict(k) == []
    assert em.refuse_if_inconsistent(k) is None
    assert k["moves"] == 0, "identical sets -> the flip moves NICHTS"


def test_mirror_caps_on_too_small_fr_p():
    """FR_P becomes the UPPER LIMIT: if it is not enough, the join breaks visibly."""
    k = em.build(total=512, ratios=[183, 137, 168],
                 fr_pp=[0.377, 0.700, 0.442],
                 fr_tp=[0.688, 0.545, 0.449], mirror=True)
    row_list = em.join_verdict(k)
    assert row_list, "FR_P 0.377 -> 194 < D set 292, that must stand out"
    assert "P haelt 194" in row_list[0] and "D haelt 292" in row_list[0]


def test_mirror_with_matching_upper_bound():
    # 0.570 instead of 0.564: the D union is 292, and the
    # Lid must REACH it, otherwise it shortens P and the join reports it
    # (exactly what the test above does). 0.570 is the smallest uniform f
    # with resident_slot_count(512, f) == 292.
    k = em.build(total=512, ratios=[183, 137, 168], fr_pp=[0.570] * 3,
                 fr_tp=[0.688, 0.545, 0.449], mirror=True)
    assert em.join_verdict(k) == []
    assert [len(x) for x in k["phases"]["P"]["resident"]] == [292, 292, 292]
    assert k["moves"] == 0


def test_without_mirror_all_byte_identical():
    """The old way must not silently change."""
    a = em.build(**W128)
    b = em.build(**W128, mirror=False)
    assert a == b
    # +1 per stage against before -- that IS the correction, not a break:
    # ceil(512*0.377)=194 is what the rank holds.
    assert [len(x) for x in a["phases"]["P"]["resident"]] == [194, 359, 227]
