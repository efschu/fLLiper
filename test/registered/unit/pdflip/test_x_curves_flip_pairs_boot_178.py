"""X-curves flip price: a D>P/P>D pair never crosses a boot, and with epochs the P>D must be its D>P's next epoch.

Pure CPU; x_curves_build.flip_pairs only."""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import x_curves_build as XCB  # noqa: E402


def _f(t, d, ms, **kw):
    r = {"role": "flip", "t": t, "direction": d, "flip_user_ms": ms}
    r.update(kw)
    return r


def test_a_pair_inside_one_boot_is_priced():
    st = {}
    out = XCB.flip_pairs([_f(10.0, "D>P", 2000, source="b1", epoch=3), _f(30.0, "P>D", 1000, source="b1", epoch=4)], stats=st)
    assert out == [(8.0, 3.0, None)] and st["pairs_user"] == 1 and "pairs_broken_boot" not in st


def test_the_last_d_to_p_of_a_boot_is_never_priced_with_the_next_boots_p_to_d():
    st = {}
    out = XCB.flip_pairs([_f(10.0, "D>P", 2000, source="b1"), _f(500.0, "P>D", 1000, source="b2")], stats=st)
    assert out == [] and st["pairs_broken_boot"] == 1


def test_the_calibration_tag_is_the_boot_key_without_a_source():
    st = {}
    out = XCB.flip_pairs([_f(10.0, "D>P", 2000, tag="c1"), _f(20.0, "P>D", 1000, tag="c2")], stats=st)
    assert out == [] and st["pairs_broken_boot"] == 1


def test_a_p_to_d_without_its_own_d_to_p_does_not_adopt_an_older_one():
    st = {}
    out = XCB.flip_pairs([_f(10.0, "D>P", 2000, source="b1", epoch=3), _f(90.0, "P>D", 1000, source="b1", epoch=6)], stats=st)
    assert out == [] and st["pairs_broken_epoch"] == 1


def test_rows_without_epoch_or_boot_keep_the_old_pairing():
    out = XCB.flip_pairs([_f(10.0, "D>P", 2000), _f(30.0, "P>D", 1000)])
    assert out == [(8.0, 3.0, None)]
