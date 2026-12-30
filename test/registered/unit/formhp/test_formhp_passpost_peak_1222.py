"""nemochonk-1222 (v100, the distributor never books less than is needed): the fixed post of a prefill pass is the largest hold
a pass ever had, not the 4096-row figure times the width -- at 8192 rows that stood 188 MiB under the hold of 21.12. (3246 MiB at a context of 411 566).
A hold above the post is named at runtime, once per new largest. CPU, plain pytest."""
import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_construct as C
from flliper.srt import formhp_plan as fp
from flliper.srt import formhp_vram_ledger as vl

PEAKS = C.ML5_POOL_PASS_PEAKS


# ------------------------------------------------------------------------------------------------------------------------------- the pass post
@pytest.fixture
def profile(monkeypatch):
    monkeypatch.setattr(vl, "room_lender_armed", lambda: False)
    before = fp.model_profile()
    fp.set_model_profile({"side_by_need": True, "pass_mib_at_4096": C.ML5_POOL_PASS_MIB_AT_4096, "pass_peaks": PEAKS})
    yield monkeypatch
    fp.set_model_profile(dict(before) or None)


def test_every_measured_hold_fits_the_post_of_its_width(profile):
    for rows, mib, boots, where in PEAKS:
        assert vl.pass_post_mib(rows) >= mib and boots >= 1, where
        assert "boot" in where, "every number names where it was read"
    widths = list(range(4096, 16385, 256))
    posts = [vl.pass_post_mib(w) for w in widths]
    assert posts == sorted(posts)
    assert vl.pass_post_mib(8192) == 3522 and vl.pass_post_mib(11776) == 4149 and vl.pass_post_mib(14720) == 4664, [vl.pass_post_mib(w) for w in (8192, 11776, 14720)]
    assert vl.pass_post_mib(8192) - 2 * C.ML5_POOL_PASS_MIB_AT_4096 == 464, "the old rule stood 464 MiB under the hold measured at 8192 rows"
    assert vl.pass_post_mib(20480) >= 4954 * 20480 / 16384, "beyond the widest measured pass: at least in proportion"


#: what the MTP head's reading of a prompt's end took, 95B on a2503b696b, passes of up to 8 192 rows (FORMHP-PFPOOL PASS): (rows, kept pool, beside it, where). It reads the last 32 768 tokens behind every piece,
#: some 0.11 MiB a row, whatever the context and however many sessions. In new memory beside the pool the hold went over the post; in the pool the pass has just left nearly nothing lies beside it
TAIL_BESIDE = ((8192, 2114, 916, "the first wide pass of a boot"), (4716, 3324, 648, "18 865 tokens"), (7790, 3522, 792, "189 585 tokens, the first piece within the last 32 768 of 220 745"), (7653, 3522, 734, "197 238 tokens"))
TAIL_INSIDE = ((8192, 1352, 124, "the first wide pass of a boot"), (8154, 2928, 0, "73 602 tokens"), (8149, 3048, 2, "57 043 tokens"), (6626, 3476, 282, "33 131 tokens"))
PACKET = 256                                                                 # the exchange's packet, a post of its own beside every pass


def test_what_the_mtp_head_reads_lies_in_the_pool_and_the_pass_stays_under_its_post(profile):
    post = vl.pass_post_mib(8192)
    hold = lambda x: x[1] + max(0, x[2] - PACKET)  # noqa: E731
    assert [hold(x) for x in TAIL_INSIDE] == [1352, 2928, 3048, 3502] and max(map(hold, TAIL_INSIDE)) <= post
    assert [hold(x) - post for x in TAIL_BESIDE] == [-748, 194, 536, 478]     # .. which nothing had booked
    assert all(0.09 < beside / rows < 0.14 for rows, _pool, beside, _where in TAIL_BESIDE)
    import inspect

    from flliper.srt import formhp_model_switches as MS

    assert "FLLIPER_FORMHP_PFPOOL_DRAFT_TAIL" not in inspect.getsource(MS)     # no model is started with it off
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_PFPOOL_DRAFT_TAIL.get() is True


def test_a_low_measurement_between_two_never_pulls_the_post_down():
    assert vl.pass_peak_mib(12288, ((8192, 3000, 1, ""), (12288, 3100, 1, ""), (16384, 5000, 1, ""))) == pytest.approx(4000.0)
    assert vl.pass_peak_mib(12288, ((8192, 3000, 1, ""), (12288, 4500, 1, ""), (16384, 5000, 1, ""))) == pytest.approx(4500.0)
    assert vl.pass_peak_mib(12288, ((8192, 3000, 1, ""),)) == pytest.approx(4500.0) and vl.pass_peak_mib(4096, ((8192, 3000, 1, ""),)) == 3000.0
    assert vl.pass_peak_mib(4096, ()) == 0.0
    assert vl.pass_peak_mib(12288, ((8192, 3000, 1, ""), (12288, 3100, 40, ""), (16384, 5000, 1, ""))) == 3100.0, "a width many boots measured books its own largest"


def test_a_profile_without_peaks_books_as_before(profile):
    fp.set_model_profile({"side_by_need": True, "pass_mib_at_4096": 1529.0})
    assert vl.pass_post_mib(8192) == 3058 and vl.pass_post_mib(4096) == 1529
    fp.set_model_profile({"pass_peaks": PEAKS})
    assert vl.pass_post_mib(8192) == 0, "a model that does not book side posts by need"


def test_a_hold_above_the_post_is_named_once_per_new_largest(monkeypatch, caplog):
    monkeypatch.setattr(vl, "pass_post_booked_mib", lambda: 3368.0)
    monkeypatch.setattr(vl, "_PASS_HOLD", {"said_mib": 0.0, "over": 0.0, "max_mib": 0.0})
    with caplog.at_level(logging.WARNING):
        assert not vl.note_pass_hold(2690, 278, 7741, 7741)
        assert vl.note_pass_hold(3000, 400, 8192, 411566) and vl.note_pass_hold(3000, 402, 8192, 411566)
        assert vl.note_pass_hold(3100, 500, 8192, 411566)
    msgs = [r.getMessage() for r in caplog.records]
    assert len(msgs) == 2 and "FORMHP-PASS-POST EXCEEDED rows=8192 ctx_end=411566 hold=3400 MiB" in msgs[0] and "by 32 MiB" in msgs[0] and "3 pass(es)" in msgs[1]
    monkeypatch.setattr(vl, "pass_post_booked_mib", lambda: 0.0)
    assert not vl.note_pass_hold(9000, 9000, 8192, 0), "a plan without the post has nothing to exceed"


#: 422b-1228, the 422B's wide passes of nacht78 and nacht79 (28.12.): (rows, the longest range, the most such a pass held: the kept pool behind it and its peak outside). Its post is 3 700 MiB (FLLIPER_FORMHP_PASS_POST_MIB)
HELD_422B = ((5883, 3835, 2954), (6000, 3952, 2334), (7693, 4096, 3178), (11111, 4096, 3570), (11112, 4096, 3284), (11111, 6144, 4078), (11112, 6144, 3732), (12191, 6144, 3346), (14584, 4096, 3792))
POST_422B, WIDTH_422B = 3700, 12288


def test_a_wide_pass_of_the_422b_stays_under_its_post(monkeypatch):
    """Red where the ranges of a pass get longer than those whose hold is booked, or the passes wider."""
    from flliper.srt import formhp_pf_overlap as PO
    from flliper.srt import formhp_piece as P

    monkeypatch.setattr(P, "ring", lambda: 4)
    monkeypatch.setenv(P.ENV, str(WIDTH_422B))
    PO.reset_range_policy(0)
    P.reset()
    P.STATE["base"] = 4096
    try:
        widest, of = P.widest(4096), {}
        for rows, longest, held in HELD_422B:
            cuts = [0] + PO.range_cuts(rows, 2048, 4, 1024) + [rows]
            of[rows] = max(y - x for x, y in zip(cuts, cuts[1:]))
            if longest >= of[rows] and longest <= P.range_rows() and rows <= widest:
                assert held <= POST_422B, (rows, longest)
        assert widest == WIDTH_422B and max(of.values()) == P.range_rows() == 4096
        assert [h for _r, x, h in HELD_422B if h > POST_422B and x > 4096] == [4078, 3732] and HELD_422B[-1][2] > POST_422B      # what the two limits keep out: longer ranges, and four of them
    finally:
        P.reset()


def test_each_wide_pass_names_what_it_held_against_the_book(monkeypatch, caplog):
    from flliper.srt import formhp_piece as P

    monkeypatch.setattr(vl, "pass_post_booked_mib", lambda: 3700.0)
    monkeypatch.setattr(vl, "_PASS_HOLD", {"said_mib": 0.0, "over": 0.0, "max_mib": 0.0})
    monkeypatch.setattr(P, "ring", lambda: 4)
    P.reset()
    P.STATE["base"] = 4096
    try:
        with caplog.at_level(logging.INFO):
            assert not vl.note_pass_hold(3494, 76, 11111, 100000) and not vl.note_pass_hold(2478, 0, 4000, 4000)
            assert vl.note_pass_hold(3792, 0, 14584, 85420)
        said = [r.getMessage() for r in caplog.records]
        assert len(said) == 3 and said[0].startswith("FORMHP-PASS-POST a pass of 11111 rows up to token 100000 held 3570 of the 3700 MiB booked") and said[0].endswith("in 3 ranges of at most 4096 rows")
        assert "14584 rows" in said[1] and "held 3792 of the 3700" in said[1] and "EXCEEDED rows=14584" in said[2]
    finally:
        P.reset()


def test_a_prompts_keys_and_values_are_not_held_against_the_post(monkeypatch, caplog):
    """They are booked for their prompt by its length (formhp_kvstream.arena_admit). A pass of 12 288 rows of NemoChonk-Flash-422B: 3 624 MiB behind 98 304 tokens, 612 of them the prompt's; the same pass of a prompt of
    250 000 tokens has 1 557 MiB of them."""
    from flliper.srt import formhp_piece as P

    monkeypatch.setattr(vl, "pass_post_booked_mib", lambda: 3700.0)
    monkeypatch.setattr(vl, "_PASS_HOLD", {"said_mib": 0.0, "over": 0.0, "max_mib": 0.0})
    monkeypatch.setattr(P, "ring", lambda: 4)
    P.reset()
    P.STATE["base"] = 4096
    try:
        with caplog.at_level(logging.INFO):
            assert not vl.note_pass_hold(3624, 0, 12288, 98304, 612) and not vl.note_pass_hold(4569, 0, 12288, 245760, 1557)
            assert vl.note_pass_hold(4569, 0, 12288, 245760), "without them it is above"
            assert vl.note_pass_hold(6500, 0, 12288, 245760, 1557), "and a pass that takes more than the post itself is named all the same"
            assert not vl.note_pass_hold(1000, 20, 4096, 4096, 1200), "never below nothing"
        said = [r.getMessage() for r in caplog.records]
        assert [m.startswith("FORMHP-PASS-POST a pass of 12288 rows") for m in said] == [True, True, True, False, True, False] and "held 3012 of the 3700" in said[0] and said[0].endswith("in 3 ranges of at most 4096 rows")
        assert "EXCEEDED" in said[3] and "EXCEEDED" in said[5]
    finally:
        P.reset()


def test_the_arenas_of_the_kept_pool_are_counted_and_no_others(monkeypatch):
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_kvstream as KS

    h = lambda arena, there, pool, n: NS(arena=arena, k=object() if there else None, in_pool=pool, nbytes=lambda: n << 20)  # noqa: E731
    monkeypatch.setattr(KS, "_HOLD", {1: h(True, True, True, 612), 2: h(False, True, True, 50), 3: h(True, False, True, 70), 4: h(True, True, False, 90)})
    assert KS.arena_in_pool_bytes() == 612 << 20


def test_the_pass_end_hands_its_hold_over():
    import inspect

    from flliper.srt import formhp_pfpool as PP

    src = inspect.getsource(PP.note_outside)
    assert "note_pass_hold(int(lp[\"pool_after\"])" in src and src.index("PASS id=%d") < src.index("note_pass_hold(")
