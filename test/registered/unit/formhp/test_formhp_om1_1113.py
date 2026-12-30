# SPDX-License-Identifier: Apache-2.0
"""formhp-om1-1113 (OM1B5): the two boots that died in the same PFGRAPH replay on the 5090, and the OOM step that must see every card OOM.

164531 (boot_weg2_dkrnfnvfp4bbar1sw311131645_0da6acb40a_1113_164531.D.log, TP0) and 161217 (..._f96bf8cf9e_1113_161217.D.log):
  * ``FORMHP-CHUNK-FIT STREAMS ... private pools free live 986 MiB vs record 794`` (161217: 984 vs 792), then
    ``FORMHP-CHUNK-FIT rows=64 need=462 MiB avail=489 MiB (free 575 + cache 1516 - graph-private 794)``: the fit subtracted the last PDFLIP-GRAPH-POOL
    RECORD, the graph / tag pools had grown 192 MiB since; with the live 986 the avail is 297 MiB < 462 and the pass lends rows like the passes before it.
    Pinned: the live figure (kept pass pools left out) raises the graph-private term, never lowers it, ignores a stale census, is switchable.
  * a driver-level cuMemCreate OOM (tms_set_spans rc=2) never reaches the torch OOM observer: the card's OOM step did not move for it.
    Pinned: ``formhp_vram_ledger.driver_oom`` and ``TmsSpans.set_spans`` raise this card's step once per boot, like a torch OOM.
  * FORMHP-SLOTS ``gap=-36 ... unlisted=-4565MiB``: a gap below zero is rows ABOVE the boot plan (target <= 0, verdict OK) -- named ``over_plan``,
    ``unlisted`` is never negative.
CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_vramledger_1029 import FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_slots_budget as sb  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as D  # noqa: E402
from flliper.srt.planner import graph_pool_ledger as gpl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
OWN = 0x385C8010
KEPT = (0, 15)


def _seg(stream, total, active, pool=(0, 0), device=0):
    return {"device": device, "stream": stream, "total_size": total * MIB, "active_size": active * MIB, "segment_pool_id": pool}


#: the shape: general free on other streams, graph / tag pools 986 MiB free, optionally a kept pass pool with 1846 MiB free
def _segs(kept_free=0):
    s = [_seg(OWN, 100, 99), _seg(0x1000, 600, 100), _seg(0, 3000, 3000, pool=(0, 3)), _seg(0, 986 + 3000, 3000, pool=(0, 4))]
    if kept_free:
        s.append(_seg(OWN, 1880, 1880 - kept_free, pool=KEPT))
    return s


@pytest.fixture(autouse=True)
def _state(monkeypatch, tmp_path):
    for k in ("FLLIPER_FORMHP_CHUNK_FIT_LIVE_GRAPH_MAX", "FLLIPER_FORMHP_CHUNK_FIT_LIVE_GRAPH_MAX_AGE_S", "FLLIPER_FORMHP_VRAMLEDGER_DRIVER_OOM",
              "FLLIPER_FORMHP_CHUNK_FIT_LIVE_GRAPH_PRIVATE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", str(tmp_path / "ledger.json"))
    monkeypatch.setattr(cf, "STREAMS", dict(t=-1e18, n=0, us_sum=0.0, us_last=0.0, last=None, prev={}))
    gpl._LAST_PRIVATE_FREE.update(bytes=None, excluded=0)
    vl._CARD["ledger"] = None
    yield
    gpl._LAST_PRIVATE_FREE.update(bytes=None, excluded=0)
    vl._CARD["ledger"] = None


def _record(mib):
    gpl._LAST_PRIVATE_FREE.update(bytes=int(mib * MIB), excluded=0)


def _torch():
    return types.SimpleNamespace(cuda=types.SimpleNamespace(current_device=lambda: 0, current_stream=lambda: types.SimpleNamespace(cuda_stream=OWN)))


def _census(monkeypatch, segs, kept=()):
    from flliper.srt import formhp_pfpool as pp

    monkeypatch.setattr(cf, "_segments_snapshot", lambda *a, **k: (segs, "fast"))
    monkeypatch.setattr(pp, "kept_pool_ids", lambda: list(kept))
    return cf.streams_sample(_torch(), 0, 0, now=time.monotonic(), log=False)


# ---- the census names the graph / tag pools' live free, the kept pass pools left out ---------------------------------------------------
def test_census_splits_graph_tag_from_kept_pools():
    c = cf.stream_census(_segs(kept_free=1846), 0, OWN, [KEPT])
    assert c["graph_free"] == 986 * MIB and c["private_free"] == (986 + 1846) * MIB
    c2 = cf.stream_census(_segs(kept_free=1846), 0, OWN, [])
    assert c2["graph_free"] == (986 + 1846) * MIB                       # no kept pool named: every private pool is graph / tag
    assert cf.stream_census(_segs(), 0, OWN)["graph_free"] is None      # kept pools not named: no live figure (the record stands)


def test_live_graph_private_raises_the_term_over_a_stale_record(monkeypatch):
    _record(794)
    assert cf.graph_private_free_bytes() == 794 * MIB                   # no census yet: the record alone (as before)
    assert _census(monkeypatch, _segs(), [KEPT]) is not None
    assert cf.graph_private_free_bytes() == 986 * MIB                   # Live 986 vs record 794
    _record(1200)
    assert cf.graph_private_free_bytes() == 1200 * MIB                  # never lowers the record's figure


def test_kept_pass_pools_are_not_counted_as_graph_private(monkeypatch):
    _record(986)
    _census(monkeypatch, _segs(kept_free=1846), [KEPT])
    assert cf.graph_private_free_bytes() == 986 * MIB                   # the kept pools' 1846 MiB stay in ``cache`` (decide counts them live)


def test_a_stale_or_future_census_and_the_switch_leave_the_record(monkeypatch):
    _record(794)
    _census(monkeypatch, _segs(), [KEPT])
    assert cf.graph_private_free_bytes() == 986 * MIB
    cf.STREAMS["last"]["t"] = time.monotonic() - 60.0
    assert cf.graph_private_free_bytes() == 794 * MIB                   # older than two census periods
    cf.STREAMS["last"]["t"] = time.monotonic() + 600.0
    assert cf.graph_private_free_bytes() == 794 * MIB                   # a clock that is not this one
    cf.STREAMS["last"]["t"] = time.monotonic()
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_FIT_LIVE_GRAPH_MAX", "0")
    assert cf.graph_private_free_bytes() == 794 * MIB                   # switch off = the record alone


def test_the_fit_counts_192_mib_less_cache_in_the_164531_state(monkeypatch):
    """rows=64: cache 1516 -> avail 489 against the record; the live figure takes the 192 MiB of pool growth out of the general cache."""
    _record(794)
    card = types.SimpleNamespace(cuda=types.SimpleNamespace(memory_reserved=lambda *a, **k: int((28687 + 1516) * MIB),
                                                            memory_allocated=lambda *a, **k: int(28687 * MIB)))
    from flliper.srt import formhp_pfpool as pp

    monkeypatch.setattr(pp, "on", lambda: False)
    before = cf.general_cache_bytes(card, None)
    _census(monkeypatch, _segs(), [KEPT])
    after = cf.general_cache_bytes(card, None)
    assert before == (1516 - 794) * MIB and after == (1516 - 986) * MIB and before - after == 192 * MIB
    need, avail_before, avail_after = 462, 489, 489 - 192
    assert avail_before >= need > avail_after                           # the pass no longer walks in without the room it needs


# ---- a driver cuMemCreate OOM raises the card's step ------------------------------------------------------------------------------------
def _ledger(tmp_path, step=0):
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(reserve=0, step=step), key="k", boot="t1",
                        mem=FakeMem(total_mib=32111, free_mib=1, alloc_mib=32111), path=str(tmp_path / "ledger.json"))
    vl._CARD["ledger"] = led
    return led


def test_driver_oom_raises_the_step_once_per_boot(tmp_path):
    led = _ledger(tmp_path)
    line = vl.driver_oom(488 * MIB, "tms_set_spans rc=2")
    assert line and "OOM-RESERVE card=0 0 -> 256 MiB" in line and "tried 488 MiB" in line
    ent = vl.card_entry("k", 0, str(tmp_path / "ledger.json"))
    assert ent["oom_step_mib"] == 256 and ent["events"][-1]["kind"] == "up"
    again = vl.driver_oom(20 * MIB, "tms_set_spans rc=2")
    assert "named only" in again and vl.card_entry("k", 0, str(tmp_path / "ledger.json"))["oom_step_mib"] == 256 and led.ooms == 2


def test_driver_oom_is_a_no_op_without_a_ledger_or_with_the_switch_off(tmp_path, monkeypatch):
    assert vl.driver_oom(MIB, "x") is None                              # no armed ledger
    _ledger(tmp_path)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_DRIVER_OOM", "0")
    assert vl.driver_oom(MIB, "x") is None
    assert vl.card_entry("k", 0, str(tmp_path / "ledger.json")) == {}


class _Spans(D.TmsSpans):
    def __init__(self, rc, mapped=100 * MIB):
        self._mapped, self.rc = mapped, rc
        self._set = lambda *a: self.rc
        self._info = object()

    def info(self, ptr):
        return D.AllocInfo(1 << 40, self._mapped, 0, True)

    def _driver_free(self):
        return 10 << 30


def test_set_spans_rc2_feeds_the_card_step_and_other_rcs_do_not(tmp_path):
    _ledger(tmp_path)
    assert _Spans(rc=0).set_spans(0x1000, [(0, 600 * MIB)], now=True) == 0
    assert _Spans(rc=-12).set_spans(0x1000, [(0, 600 * MIB)], now=True) == -12   # the floor refusal's own rc: no OOM
    assert vl.card_entry("k", 0, str(tmp_path / "ledger.json")) == {}
    assert _Spans(rc=D.TMS_RC_OUT_OF_MEMORY).set_spans(0x1000, [(0, 600 * MIB)], now=True) == D.TMS_RC_OUT_OF_MEMORY
    ent = vl.card_entry("k", 0, str(tmp_path / "ledger.json"))
    assert ent["oom_step_mib"] == 256 and abs(ent["events"][-1]["need_mib"] - 500.0) < 1.0   # 600 asked - 100 mapped
    assert _Spans(rc=D.TMS_RC_OUT_OF_MEMORY).set_spans(0x1000, [(0, 600 * MIB)], now=False) == D.TMS_RC_OUT_OF_MEMORY  # a plan-only call: nothing mapped


# ---- FORMHP-SLOTS: a gap below zero is rows above the plan, never a negative "unlisted" ---------------------------------------------------
def _line(plan, now):
    out = []
    sb.reset_for_tests()
    sb.set_plan([plan], 528, 128)
    sb.note_slots(now, 71296)
    sb.sample(None, 0.0, emit=out.append)
    return out[0]


def test_slots_line_names_over_plan_and_never_prints_a_negative_unlisted():
    line = _line(110, 146)
    assert "gap=-36 slots (-4565 MiB)" in line and "over_plan=4565MiB(36 slots" in line and "unlisted=0MiB" in line and "unlisted=-" not in line
    below = _line(104, 92)
    assert "gap=+12 slots (1522 MiB)" in below and "over_plan" not in below and "unlisted=1522MiB" in below   # a positive gap is explained as before
