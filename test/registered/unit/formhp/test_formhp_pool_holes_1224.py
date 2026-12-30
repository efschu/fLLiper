# SPDX-License-Identifier: Apache-2.0
"""FORMHP-HOLES (qwen-1224): what the general pool's free bytes beside live blocks are made of. The Qwen at rest: 547 MiB in 99 segments of 34 streams, and no line that said whose."""
from __future__ import annotations

import importlib.util
import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_pool_census as pc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
_spec = importlib.util.spec_from_file_location("_ph", os.path.join(os.path.dirname(__file__), "test_formhp_pool_census_1106.py"))
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)
MIB, seg, blk = C.MIB, C._seg, C._blk
A, F, P = "active_allocated", "inactive", "active_pending_free"
S1, S2, S3 = 0x41800D10, 0x417E74C0, 0x77
SEGS = [
    seg(S1, [blk(3, A), blk(17, F)]), seg(S1, [blk(9, A), blk(5, A), blk(6, F)]),                                             # one stream, two segments for 17 MiB
    seg(S2, [blk(2, A), blk(18, F)]),
    seg(S2, [blk(1, A), blk(1, F)]),                                                                                        # a small one
    seg(S3, [blk(62, A), blk(105, F), blk(3, P)]),                                                                          # one request's segment, most of it given back
    seg(S3, [blk(64, F)]), seg(S3, [blk(5, A), blk(15, F)], pool=C.TAG), seg(S3, [blk(1, A), blk(19, F)], device=1),        # a whole one, another pool's, another card's
]


@pytest.fixture(autouse=True)
def _clean():
    pc.reset_for_tests()
    yield
    pc.reset_for_tests()


def test_the_free_bytes_taken_apart():
    h = pc.holes(SEGS, 0)
    assert (h["free"] // MIB, h["segs"]) == (17 + 6 + 18 + 1 + 105, 5)
    assert {k: [r[0], r[1] // MIB, r[2] // MIB] for k, r in h["kinds"].items()} == {"pack": [3, 19, 41], "small": [1, 1, 1], "own": [1, 65, 105]}
    assert {k: [r[0], r[1] // MIB, r[2] // MIB] for k, r in h["streams"].items()} == {S1: [2, 17, 23], S2: [2, 3, 19], S3: [1, 65, 105]}
    assert [(f // MIB, t // MIB, n, b // MIB, st) for f, t, n, b, st in h["top"]][:2] == [(105, 170, 2, 62, S3), (18, 20, 1, 2, S2)]
    assert h["less"] // MIB == (2 * 20 - 2 * 12) + (20 - 12), "9 + 3 fill one segment of 12, 5 takes a second; the 2 of the other stream a third"
    assert h["free"] == next(r for r in pc.pool_rows(SEGS, 0) if r["label"] == "general")["split"], "the same bytes as in the line above it"


@pytest.mark.parametrize("blocks, n", [([], 0), ([12], 1), ([9, 3], 1), ([9, 5, 3], 2), ([7, 7, 5, 5], 2), ([10, 10, 10], 3), ([3, 3, 9, 9], 2)])
def test_packed_anew(blocks, n):
    assert pc._packed([b * MIB for b in blocks], 12 * MIB) == n


def test_a_segment_that_grows_gives_its_pages_back():
    s = dict(SEGS[0], is_expandable=True)
    assert pc.holes([s], 0)["free"] == 0


def test_the_line(caplog, monkeypatch):
    from flliper.srt import formhp_pfpool as pp

    caplog.set_level(logging.INFO, logger=pc.logger.name)
    monkeypatch.setitem(pp._STREAM_NAMES, S2, "st:formhp_kv_ahead.py:88 copier")
    lines = lambda: [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-HOLES")]                 # noqa: E731
    assert pc.sample(SEGS, 0, now=100.0) is not None and len(lines()) == 1
    x = lines()[0]
    assert "147 MiB free beside live blocks in 5 segments" in x and "of 20 MiB (requests of 1 to 10): 3 with 19 live and 41 free" in x and "would take 24 less" in x
    assert "0x77 105 in 1, 0x41800d10 23 in 2, st:formhp_kv_ahead.py:88 copier 19 in 2" in x and "the largest: 105 of 170 (2 live, up to 62; 0x77)" in x
    pc.sample(SEGS[:4], 0, now=130.0)
    assert len(lines()) == 1, "a minute between two"
    pc.sample(SEGS, 0, now=170.0)
    assert len(lines()) == 1, "nothing has moved"
    pc.sample(SEGS[:4], 0, now=240.0)
    assert len(lines()) == 2 and "42 MiB free" in lines()[1]


def test_it_never_stands_in_the_way(caplog, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(pc, "holes", lambda *a: 1 / 0)
        assert pc.sample(SEGS, 0, now=1.0) is not None and not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert pc.holes(None) == {"free": 0, "segs": 0, "kinds": {}, "streams": {}, "top": [], "less": 0, "pack": 20 * MIB}


def test_many_streams_are_summed_up():
    h = pc.holes([seg(1000 + i, [blk(2, A), blk(18, F)]) for i in range(40)], 0)
    t = pc.holes_text(h)
    assert t.count("0x") == pc.HOLES_STREAMS + pc.HOLES_SEGS and f"{40 - pc.HOLES_STREAMS} more {18 * (40 - pc.HOLES_STREAMS)}" in t and "would take 320 less" in t
