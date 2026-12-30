"""P0B-LISTED-MEMO (port of htsglang PPHASE-GAPS-1024, tests: test_pphase_gaps_listed_memo_1024.py): live lines and the effect on F1.

The F1 room question of package 0 reads the same census as the claim (``unsecured_keys_lo``): on a mostly copied arena it asked the #1459 index
again for every copied slot (15 ms at 65536 slots). The memo asks only the slots it has not confirmed at their generation. Here: the
ON / BLOCKED lines carry their inputs, FEATURE-EFFECT ``p0b-memo`` measures the census ms and the memo share, and one F1 question on a
copied 65536-slot arena is cheaper with the memo warm than without.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

L3_ASYNC_REAL = True

import logging
import re
import shutil
import time

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt.environ import envs
from flliper.srt.mem_cache import l3_secured as l3s

from test_p0_schedfree_1103 import _pool, _real_arena  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc (arena.c)")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    fe.reset_for_tests()
    l3s._MEMO_SAID.clear()
    monkeypatch.setattr(l3s, "request", lambda arena, slots: len(slots))
    monkeypatch.setattr(l3s, "LISTED_MEMO", True)
    yield
    fe.reset_for_tests()
    l3s._MEMO_SAID.clear()


def test_the_on_line_the_second_census_asks_nothing_and_the_feature_effect_line(tmp_path, caplog):
    a, be = _real_arena(tmp_path, 4096, secured=range(4096))
    with caplog.at_level(logging.INFO):
        l3s.unsecured_keys_lo(a, be)
        l3s.unsecured_keys_lo(a, be)
        fe._STATE["t0"] = fe._clock() - 1e6
        lines = [x for x in fe.tick() if "name=p0b-memo" in x]
    assert "P0B-MEMO ON fn=LISTED_MEMO" in caplog.text and "record_copied=4096" in caplog.text and "asked=4096" in caplog.text
    f = dict(re.findall(r"(\w+)=(\S+)", lines[0]))
    assert f["censuses"] == "2" and f["asked"] == "4096" and f["memo"] == "4096" and f["memo_share"] == "0.50"
    print("LIVE-LINE", lines[0][:460])


def test_the_blocked_line_names_the_switch(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(l3s, "LISTED_MEMO", False)
    a, be = _real_arena(tmp_path, 256, secured=range(256))
    with caplog.at_level(logging.INFO):
        l3s.unsecured_keys_lo(a, be)
    assert "P0B-MEMO BLOCKED fn=LISTED_MEMO reason=switch_off" in caplog.text


def test_f1_on_a_copied_65536_slot_arena_is_cheaper_with_the_memo(tmp_path, monkeypatch):
    a, be = _real_arena(tmp_path, 65536, secured=range(65536))
    pool = _pool(a, be)

    def best(memo):
        monkeypatch.setattr(l3s, "LISTED_MEMO", memo)
        b = 1e9
        for _ in range(4):
            t = time.perf_counter()
            pool.claim_would_refuse(["x"])
            b = min(b, time.perf_counter() - t)
        return b * 1e3

    cold = best(False)
    warm = best(True)
    print("\nP0B F1-WITH-MEMO slots=65536 copied: no memo=%.1f ms, memo warm=%.1f ms" % (cold, warm))
    assert warm < cold * 0.75
