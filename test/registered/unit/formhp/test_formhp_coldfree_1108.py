"""formhp-coldfree-1108: the kept pass pool's credit under ``expandable_segments:True``.

230v7u (af0c50c17), ``boot_weg2_dkrnfnvfp4bbar1sw311081741_af0c50c179_1108_174125.D.log`` TP0:

* ``FORMHP-PFPOOL PASS id=11 rows=15680 ... pool_after_mib=4374`` -- the lend's first pass cut the kept pool (2 segments, census
  ``kept[0.23]=4434/168 ... segs 2/0empty``).
* ``CREDIT-USABLE ON rows=8192 mode=fragments credit=14 MiB of free=4210 MiB (packing ... 14 MiB at the lend's widest 15680 rows ...
  wholly free segments 0, split-segment free 4210)`` -> ``CHUNK-FIT rows=1344 ... avail=2509`` -> ``KVELASTIC grow slots_per_layer=79->44
  demoted=1678`` (room 5686 -> 10089 MiB, ``LEND-VICTIMS cpu=1678 cpu_share=1.000``).
* the next passes 12/13/14 (14592 / 11904 / 5627 rows) ran INSIDE that pool with ``grow_mib=0``; the card kept ``free_at_peak=6049`` MiB
  (VRAMLEDGER UNBOOKED) while ~2000 experts sat on the CPU and decode rounds beside the held room read 286-451 cold lookups.

Cause: package R's packing (formhp-paketr-1103, 03.11.) takes the pool's SEGMENT sizes as the pass's allocation set ("from kMinLargeAlloc on an
allocation gets its OWN segment"); expandable segments (formhp §100, 06.11.) put every allocation of the stream into one growing segment, so the
4.3-GiB segment never fits any of its own free blocks.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20


def _red(check, *args) -> None:
    with pytest.raises(AssertionError):
        check(*args)


class _Pool:
    n = 0

    def __init__(self, segments):
        _Pool.n += 1
        self.id = (0, 9100 + _Pool.n)
        self.segments = segments

    def snapshot(self, include_traces=False):
        return list(self.segments)


def _seg(blocks_mib, expandable=False):
    """``blocks_mib``: [(state, MiB)] with state 'a' (live) / 'f' (free)."""
    blocks = [{"state": "active_allocated" if s == "a" else "inactive", "size": int(m * MIB)} for s, m in blocks_mib]
    out = {"total_size": int(sum(m for _, m in blocks_mib) * MIB), "blocks": blocks}
    if expandable:
        out["is_expandable"] = True
    return out


def _pool_230v7u():
    """The kept pool after PASS id=11: 4374 MiB, 164 MiB live, 4210 MiB free, largest free block 1185 MiB, two expandable segments."""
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
    pp._KEPT.clear()
    pp._KEPT["pass"] = _Pool(_pool_230v7u())
    pp._LEND["rows_max"] = 15680
    pp._CREDIT_CACHE.update(key=None, free=0, whole=0, split=(), packed=0)
    pp._EVID.update(lend=None, passes=[])
    pp.STATS["passes"] = int(pp.STATS.get("passes", 0)) + 1
    yield pp
    pp._EVID.update(lend=None, passes=[])
    pp._KEPT.clear()
    pp._LEND["rows_max"] = 0
    pp._CREDIT_CACHE.update(key=None, free=0, whole=0, split=(), packed=0)
    pp._SHARED_EXP["free"] = 0


def _refresh():
    pp.STATS["passes"] = int(pp.STATS.get("passes", 0)) + 1  # a new credit-cache key (the snapshot walk runs again)


# the decision at the lend's widest width: measured 5208 MiB at 15680 rows less the credit, + kv staging 255 MiB, against avail 2509 MiB
# less the 1024-MiB plan line (the CHUNK-FIT budget)
def _need_15680(credit: int) -> int:
    return max(0, 5208 * MIB - int(credit)) + 255 * MIB


def _fits_without_a_second_lend(credit_fn):
    need = _need_15680(credit_fn(15680))
    assert need <= (2509 - 1024) * MIB, f"15680 rows priced at {need // MIB} MiB on a 1485-MiB budget: the room lends again (230v7u 17:53:49)"


def test_repro_230v7u_the_expandable_pool_is_credited(pool):
    credit = pp.kept_credit(8192)
    parts = pp.usable_free_parts(8192)
    assert round(parts["free"] / MIB) == 4210
    assert credit == 4210 * MIB, credit // MIB
    assert pp._SHARED_EXP["free"] == 4210 * MIB
    assert pp.CREDIT_MODES["packed"] >= 1


def test_repro_230v7u_no_second_lend_at_the_lends_widest(pool):
    _fits_without_a_second_lend(pp.kept_credit)


def test_danger_expandable_packed_as_one_allocation_mutant_goes_red(pool, monkeypatch):
    """The mutant 'an expandable segment is one allocation of its whole size' (Notaus 0 = the code before) reproduces the 230v7u under-credit."""
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_PACK_EXPANDABLE", "0")
    monkeypatch.setattr(pp, "pack_expandable_on", lambda: False)
    _refresh()
    assert pp.kept_credit(8192) <= 20 * MIB  # log: credit=14 MiB of free=4210 MiB
    _red(_fits_without_a_second_lend, pp.kept_credit)


def test_fixed_segments_keep_the_packing(pool):
    """Package R's case stays: fragments of FIXED segments below every allocation of the set are not credited."""
    segs = [_seg([("f", 160)]) for _ in range(3)] + [_seg([("a", 160)]) for _ in range(6)]
    segs += [_seg([("a", 60), ("f", 100)]) for _ in range(11)]  # 1100 MiB of 100-MiB fragments < 160
    pp._KEPT["pass"] = _Pool(segs)
    pp._LEND["rows_max"] = 4096
    _refresh()
    credit = pp.kept_credit(4032)
    free = int(pp._CREDIT_CACHE["free"])
    assert free == (480 + 1100) * MIB
    assert credit <= 480 * MIB + pp.PACKED_TOL, credit // MIB
    assert pp._SHARED_EXP["free"] == 0


def test_mixed_pool_adds_only_the_expandable_free_bytes(pool):
    """Fixed segments made before the switch-on (formhp §100: 'for every NEW segment') keep the packing; the expandable ones add their free bytes."""
    fixed = [_seg([("a", 60), ("f", 100)]) for _ in range(4)] + [_seg([("a", 160)])]  # fragments: credited 0
    exp = [_seg([("a", 40), ("f", 700), ("a", 10), ("f", 250)], expandable=True)]
    pp._KEPT["pass"] = _Pool(fixed + exp)
    _refresh()
    credit = pp.kept_credit(8192)
    assert pp._SHARED_EXP["free"] == 950 * MIB
    assert 950 * MIB <= credit <= 950 * MIB + pp.PACKED_TOL, credit // MIB
    assert credit <= int(pp._CREDIT_CACHE["free"])


def test_measured_creep_still_comes_off(pool):
    """The lend's own measurement stays the authority: a pass that grew the expandable pool takes its creep off the credit."""
    pp.kept_credit(15680)
    free = int(pp._CREDIT_CACHE["free"])
    pp.note_kept_pass(15680, 80 * MIB)
    assert pp.credit_evidence(8192) == ("crept", 80 * MIB)
    assert pp.kept_credit(8192) == free - 80 * MIB


def test_invariant_credit_never_above_free(pool):
    for rows in (1024, 4096, 8192, 15680):
        _refresh()
        assert pp.kept_credit(rows) <= int(pp._CREDIT_CACHE["free"]), rows

