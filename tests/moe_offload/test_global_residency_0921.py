"""The slot count follows the GLOBAL residency, not that of its own rank.

fnFL2w24, measured: P (tp1) wrote 324 slots, D (tp3) wanted 512 --
and reproduced hermetically, each D-rank computes its OWN number:

    TP0 hot=91  -> 421 slots
    TP1 hot=45  -> 467
    TP2 hot=49  -> 463

`#91/3` took `_hot_ids` as the whole resident set. Under tp1 that
holds (one rank holds everything), under tp3 each rank only knows its
own range. The store's cold set is, however, global: 512 minus ALL 188.

The launcher is the only place that knows both groups -- it dictates
the global set, just as with the store geometry (#91/1).
"""

import json
import os

import pytest

from flliper.srt.layers.moe import expert_store as es


@pytest.fixture(autouse=True)
def _clean_env(tmp_path):
    alt = os.environ.pop(es.RESIDENT_IDS_ENV, None)
    yield tmp_path
    if alt is not None:
        os.environ[es.RESIDENT_IDS_ENV] = alt
    else:
        os.environ.pop(es.RESIDENT_IDS_ENV, None)


def test_without_env_nothing_changes():
    assert es.shared_resident_ids() is None


def test_comma_list_is_read():
    os.environ[es.RESIDENT_IDS_ENV] = "3,1,2,1"
    assert es.shared_resident_ids() == frozenset({1, 2, 3})


def test_file_is_read(_clean_env):
    p = _clean_env / "res.json"
    p.write_text(json.dumps(sorted({0, 5, 9})))
    os.environ[es.RESIDENT_IDS_ENV] = str(p)
    assert es.shared_resident_ids() == frozenset({0, 5, 9})


def test_both_groups_reach_same_slot_count(_clean_env):
    """The core: 188 global resident -> 324 slots, no matter who asks."""
    p = _clean_env / "res.json"
    global_res = sorted(set(range(0, 92)) | set(range(183, 229)) | set(range(320, 370)))
    assert len(global_res) == 188
    p.write_text(json.dumps(global_res))
    os.environ[es.RESIDENT_IDS_ENV] = str(p)
    ids = es.shared_resident_ids()
    assert len(ids) == 188
    assert 512 - len(ids) == 324, "this is the number P wrote on the metal"


@pytest.mark.parametrize("roh", ["", "abc", "1,,2", "-4", "[1,2", "1.5"])
def test_bad_input_gives_none_not_half_set(roh, _clean_env):
    """A wrong global set would be a wrong slot assignment -- and that
    is data loss, not memory loss."""
    os.environ[es.RESIDENT_IDS_ENV] = roh
    assert es.shared_resident_ids() is None


def test_empty_set_is_not_an_input(_clean_env):
    p = _clean_env / "leer.json"
    p.write_text("[]")
    os.environ[es.RESIDENT_IDS_ENV] = str(p)
    assert es.shared_resident_ids() is None
