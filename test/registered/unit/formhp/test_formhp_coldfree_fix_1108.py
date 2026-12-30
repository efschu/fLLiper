"""formhp-coldfree-fix-1108 (review of a28c2f4e0): the kept pass pool's expandable credit, danger direction OOM.

* torch's ``get_free_block`` (c10/cuda/CUDACachingAllocator.cpp v2.11) SKIPS every expandable block while ``expandable_segments`` is False ("only finding
  non-expandable blocks"); formhp_expandable switches it off around every later saver region and leaves it off when re-enabling fails -> those free bytes
  serve no pass and must not be credited as packed.
* a SMALL-pool segment (``is_large`` False) serves only <= 1 MiB requests -> not packed for a pass.
* a28c2f4e0's ``continue`` also dropped a wholly free expandable segment from ``whole`` (the WIDEN credit): 230v7t3 (1108_180156)
  ``wholly free segments 1860`` / census ``kept[0.128]=1872/0 ... segs 2/1empty``.
* the CREDIT-USABLE line counts the decisions the expandable bytes alone made packed, and never shows a stale value after a fallback walk.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_expandable as fx  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20


class _Pool:
    n = 0

    def __init__(self, segments, boom=False):
        _Pool.n += 1
        self.id = (0, 9300 + _Pool.n)
        self.segments = segments
        self.boom = boom

    def snapshot(self, include_traces=False):
        if self.boom:
            raise RuntimeError("unreadable")
        return list(self.segments)


def _seg(blocks_mib, expandable=False, large=True):
    blocks = [{"state": "active_allocated" if s == "a" else "inactive", "size": int(m * MIB)} for s, m in blocks_mib]
    out = {"total_size": int(sum(m for _, m in blocks_mib) * MIB), "blocks": blocks, "is_large": bool(large)}
    if expandable:
        out["is_expandable"] = True
    return out


def _pool_230v7u():
    big = _seg([("a", 150), ("f", 1185), ("f", 1100), ("a", 14), ("f", 1000), ("f", 905)], expandable=True)
    small = _seg([("f", 20)], expandable=True)
    return [big, small]


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "min_rows", lambda: 1024)
    monkeypatch.setattr(pp, "credit_cap_on", lambda: False)
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_CREDIT_USABLE", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_PACK_EXPANDABLE", raising=False)
    fx.reset_for_tests()
    fx.STATE.update(tried=True, active=True)
    pp._KEPT.clear()
    pp._KEPT["pass"] = _Pool(_pool_230v7u())
    pp._LEND["rows_max"] = 15680
    pp._CREDIT_CACHE.update(key=None, free=0, whole=0, split=(), packed=0)
    pp._EVID.update(lend=None, passes=[])
    pp._SHARED_EXP.update(free=0, decided=0, unusable=0)
    pp.STATS["passes"] = int(pp.STATS.get("passes", 0)) + 1
    yield pp
    fx.reset_for_tests()
    pp._EVID.update(lend=None, passes=[])
    pp._KEPT.clear()
    pp._LEND["rows_max"] = 0
    pp._CREDIT_CACHE.update(key=None, free=0, whole=0, split=(), packed=0)
    pp._SHARED_EXP.update(free=0, decided=0, unusable=0)


def _refresh():
    pp.STATS["passes"] = int(pp.STATS.get("passes", 0)) + 1


def test_active_expandable_is_credited_and_counted_as_decided(pool):
    assert pp.kept_credit(8192) == 4210 * MIB
    assert pp._SHARED_EXP["free"] == 4210 * MIB
    assert pp._SHARED_EXP["decided"] == 1
    assert pp._SHARED_EXP["unusable"] == 0


def test_suspended_expandable_is_not_credited(pool):
    """Danger OOM: a pass while formhp_expandable is suspended cannot take one expandable block -- the pool's 4210 free MiB serve nothing."""
    fx.STATE["suspended"] = 1
    _refresh()
    credit = pp.kept_credit(8192)
    assert credit <= 20 * MIB, credit // MIB
    assert pp._SHARED_EXP["free"] == 0
    assert pp._SHARED_EXP["unusable"] == 1


def test_left_off_after_a_failed_reenable_is_not_credited(pool):
    fx.STATE.update(active=False, off_reason="re-enable after a saver region failed: RuntimeError: x")
    _refresh()
    assert pp.kept_credit(8192) <= 20 * MIB


def test_never_switched_by_formhp_still_credited(pool):
    """An env-configured allocator (formhp_expandable switch 0) keeps the credit: it is not formhp's off."""
    fx.STATE.update(active=False, off_reason=fx.ENV + "=0")
    _refresh()
    assert pp.kept_credit(8192) == 4210 * MIB


def test_small_pool_expandable_is_not_packed(pool):
    pp._KEPT["pass"] = _Pool([_seg([("a", 1), ("f", 300)], expandable=True, large=False), _seg([("a", 400)], expandable=True)])
    _refresh()
    credit = pp.kept_credit(8192)
    assert pp._SHARED_EXP["free"] == 0
    assert credit <= 20 * MIB, credit // MIB


def test_wholly_free_expandable_segment_stays_in_the_widen_credit(pool, monkeypatch):
    """230v7t3: 1860 MiB wholly free expandable -- a28c2f4e0 dropped it from ``whole``, the WIDEN credit fell to the staging alone."""
    monkeypatch.setattr(pp, "widen_return_frac", lambda: 1.0)
    monkeypatch.setattr(pp, "_releasable_stage_bytes", lambda: 0)
    monkeypatch.setattr(pp, "shared_on", lambda: True)
    pp._KEPT["pass"] = _Pool([_seg([("f", 1860)], expandable=True), _seg([("a", 1), ("f", 10)], expandable=True)])
    pp._LEND["rows_max"] = 5094
    _refresh()
    assert pp.kept_credit(3968) == 1870 * MIB  # inside the lend: every free byte (packed)
    assert int(pp._CREDIT_CACHE["whole"]) == 1860 * MIB
    assert pp.kept_credit(8192) == 1860 * MIB  # WIDEN: the wholly free segment goes back


def test_no_stale_expandable_value_after_a_fallback_walk(pool):
    pp.kept_credit(8192)
    assert pp._SHARED_EXP["free"] > 0
    pp._KEPT["pass"] = _Pool([], boom=True)
    _refresh()
    pp.kept_credit(8192)
    assert pp._SHARED_EXP["free"] == 0


def test_fixed_packing_decision_is_not_counted_as_expandable(pool):
    pp._KEPT["pass"] = _Pool([_seg([("f", 160)]) for _ in range(3)] + [_seg([("a", 160)]) for _ in range(3)])
    pp._LEND["rows_max"] = 4096
    _refresh()
    pp.kept_credit(4032)
    assert pp._SHARED_EXP["decided"] == 0
