# SPDX-License-Identifier: Apache-2.0
"""formhp-outtrace-1101: (1) FORMHP-PFPOOL OUTTRACE -- the cudaMalloc / cudaFree per stream of a traced pool pass (the source of the
bimodal outside term), (2) CHUNK-FIT plans to the 1-GB corridor line, the pool price keeps no margin of its own,
(3) the outside is learned per prefill form instead of formhp-oom229d-1101's blanket 2048 MiB seed, (4) the room's give-back at the
lend's end counts the kept pool it drops.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import inspect
import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("FLLIPER_FORMHP_PFPOOL_LINE", "FLLIPER_FORMHP_PFPOOL_OUTSIDE_TRACE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "1024")  # production line (the conftest pins 400 for older scenarios)
    lists = (pp._RATIO, pp._PTS, pp._OUTSIDE, pp._WIDEN, pp._WIDEN_RET, pp._FRESH, pp._FRESH_ROWS)
    dicts = (pp._KEPT, pp._LEND, pp._CREDIT_CACHE, pp.STATS, pp._CTX, pp._QSA, pp._LASTPASS, pp._OT, pp._STREAM_NAMES, pp._OUT_FORM, pp._OUT_FORM_CLEAN)
    saved_l, saved_d = [list(x) for x in lists], [dict(x) for x in dicts]
    for x in lists:
        x.clear()
    pp._KEPT.clear()
    pp._OUT_FORM.clear()
    pp._OUT_FORM_CLEAN.clear()  # formhp-outclean-1102
    pp._LEND["rows_max"] = 0
    pp._CTX["prefix"] = 0
    pp._QSA.update(ratio=0, budget=0, block_q=1)
    pp._CREDIT_CACHE.update(key=None, free=0, whole=0)
    pp._OT.update(on=False, dead=False, id=0, rows=0, t0_ns=0, t_end_ns=0, stream=0, batons=[], res_start=0)
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "_eligible_rows", lambda r: int(r) > 0)
    monkeypatch.setattr(pp, "fmt_fixed_bytes", lambda r: 0)
    yield
    for x, v in zip(lists, saved_l):
        x[:] = v
    for x, v in zip(dicts, saved_d):
        x.clear()
        x.update(v)


# ---------------------------------------------------------------------------------------------------------------------------
# (2) the plan line, booked once; no seed
# ---------------------------------------------------------------------------------------------------------------------------
def test_plan_line_default_and_floor(monkeypatch):
    assert cf.plan_line_mib() == 1024
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB")
    assert cf.plan_line_mib() == cf.PLAN_LINE_MIB == 1024
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "300")
    assert cf.plan_line_mib() == cf.NEAR_OOM_MIB          # never below the hard line


def test_fit_rows_plans_to_the_line_with_the_learned_outside_and_no_seed():
    pp._RATIO[:] = [0.75]
    pp._OUTSIDE[:] = [400 * MIB]
    pp._FRESH_ROWS[:] = [16000]
    avail = 12000 * MIB
    w = cf.fit_rows(16384, avail, 64, None, need=pp.need_bytes)
    p = pp.price_parts(w)
    assert p["outside"] == 400 * MIB                                  # learned, no blanket seed at >= 7168 rows
    assert p["need"] <= avail - 1024 * MIB < pp.price_parts(w + 64)["need"]
    assert w == 14080                                                 # (12000 - 1024 - 400) / 0.75 = 14101 -> page 64


# ---------------------------------------------------------------------------------------------------------------------------
# OUTSIDE PER FORM (replaces the seed)
# ---------------------------------------------------------------------------------------------------------------------------
def test_outside_is_learned_per_form(monkeypatch):
    forms = {7680: (2, 4096), 8960: (2, 4864), 11200: (2, 6144), 4480: (2, 2432), 3000: (1, 3000)}
    monkeypatch.setattr(pp, "planned_form", lambda r: forms.get(int(r), (1, int(r))))
    assert pp.outside_price_bytes(8960) == 0                          # nothing measured: nothing priced
    pp._OUTSIDE[:] = [244 * MIB]
    monkeypatch.setattr(pp, "planned_form", lambda r: forms.get(int(r), (1, int(r))))
    from flliper.srt import formhp_layerpf as LP

    monkeypatch.setattr(LP, "last_pass", lambda: {"rows": 8960, "k": 2, "rmax": 4864})
    pp.note_outside_form(8960, 244 * MIB)
    monkeypatch.setattr(LP, "last_pass", lambda: {"rows": 11200, "k": 2, "rmax": 6144})
    pp.note_outside_form(11200, 1878 * MIB)                           # NVFP4 1101_031038 id=2: the high mode at 6144/5056
    assert pp.outside_price_bytes(8960) == 244 * MIB                  # its own form's measurement (no blanket from the wide form)
    assert pp.outside_price_bytes(11200) == 1878 * MIB
    assert pp.outside_price_bytes(7680) == 244 * MIB                  # not run: the NEAREST wider K=2 form that ran bounds it (formhp-w64g-1103; was the max of all wider: 1878)
    assert pp.outside_price_bytes(3000) == 1878 * MIB                 # K=1 never ran: the boot's measured max
    monkeypatch.setattr(LP, "last_pass", lambda: {"rows": 8960, "k": 2, "rmax": 4864})
    pp.note_outside_form(8960, 1818 * MIB)                            # id=7: the same form went high -- learned, boot-wide
    pp.note_outside_form(8960, 300 * MIB)
    assert pp.outside_price_bytes(8960) == 1818 * MIB                 # the form's max stays inside its window (formhp-w64g-1103: the last 8 readings of the form)


def test_planned_form_without_runtime_is_sequential():
    assert pp.planned_form(9000) == (1, 9000)


# ---------------------------------------------------------------------------------------------------------------------------
# (1) OUTTRACE
# ---------------------------------------------------------------------------------------------------------------------------
T0 = 1_793_500_000_000_000  # us


def _ev(ms, action, stream, mib):
    return {"action": action, "stream": stream, "size": int(mib * MIB), "time_us": T0 + int(ms * 1000), "addr": 1}


def test_analyze_trace_names_the_stream_the_range_and_the_peak():
    PASS, COLD = 0x111, 0x222
    entries = [
        _ev(5, "segment_alloc", PASS, 4000), {"action": "alloc", "stream": PASS, "size": 10, "time_us": T0 + 6000},
        _ev(900, "segment_alloc", PASS, 4216),
        _ev(1500, "segment_alloc", COLD, 1500),                       # range 1 holds the baton
        _ev(2600, "segment_alloc", COLD, 400),                        # after the pass (ends at 2500)
        _ev(2700, "segment_free", COLD, 1900),
        _ev(-5000, "segment_alloc", COLD, 99),                        # before the window: ignored
    ]
    batons = [((T0 + 0) * 1000, 0), ((T0 + 1000_000) * 1000, 1), ((T0 + 2000_000) * 1000, 0)]
    a = pp.analyze_trace(entries, T0, T0 + 2_500_000, PASS, batons)
    assert a["pass_net"] == 8216 * MIB and a["outside_net"] == 0
    assert a["peak"] == (8216 + 1900) * MIB and a["t_peak_ms"] == 2600 and not a["in_pass"]
    assert a["at_peak"] == {PASS: 8216 * MIB, COLD: 1900 * MIB}
    cold = a["streams"][COLD]
    assert cold["by"] == {"1": 1500 * MIB, "after": 400 * MIB} and cold["alloc"] == 1900 * MIB and cold["free"] == 1900 * MIB
    assert a["hold_ms"] == {0: 1000 + 500, 1: 1000} and a["batons"] == 3 and a["pass_ms"] == 2500
    pp.name_stream(COLD, "formhp_cold_stream.py:521 __init__ <formhp-cold>")
    txt = pp.outside_trace_text(a, PASS, 7, 11200, 1914 * MIB)
    for part in ("OUTTRACE id=7 rows=11200", "pass_stream_net_mib=8216", "measured_outside_mib=1914", "peak_at_ms=2600 (after the pass)",
                 "at_peak={pass:+8216,formhp_cold_stream.py:521 __init__ <formhp-cold>:+1900}",
                 "formhp_cold_stream.py:521 __init__ <formhp-cold> +1900/-1900 n=3 @1500..2700ms by_range={1:1500,after:400}",
                 "hold_ms={0:1500,1:1000}"):
        assert part in txt, (part, txt)


def test_pages_of_expandable_segments_are_counted_and_say_whose_pool_they_are():
    """ds41-1229: a server that runs with expandable segments cuts no whole one: 172 traces of five starts said "segment_events=0 at_peak={}", and 380 MiB that a pass took beside its pool had no name. The pass's own
    stream takes from its pool AND from the general one, so the stream alone is no name either."""
    PASS, COLD, KEPT, GRAPH = 0x111, 0x222, 0x7000_0000_0000, 0x7100_0000_0000
    pp._KEPT["pass"] = types.SimpleNamespace(id=(0, 9))
    pool_of = pp._pool_names([{"address": GRAPH, "total_size": 64 * MIB, "segment_pool_id": (0, 3)}, {"address": KEPT, "total_size": 4000 * MIB, "segment_pool_id": (0, 9)},
                              {"address": 0x1000, "total_size": 1000 * MIB, "segment_pool_id": (0, 0)}])
    assert [pool_of(x) for x in (KEPT, KEPT + 4000 * MIB - 1, KEPT + 4000 * MIB, 0x1000, 0, GRAPH)] == ["pass pool", "pass pool", "gone", "general", "gone", "graph 0.3"]
    at = lambda ms, action, stream, mib, addr: {**_ev(ms, action, stream, mib), "addr": addr}  # noqa: E731
    entries = [at(5, "segment_map", PASS, 2600, KEPT), at(10, "segment_map", PASS, 20, KEPT + 2600 * MIB), at(20, "segment_map", PASS, 380, 0x1000), at(30, "segment_map", COLD, 660, 0x1000 + 400 * MIB),
               at(40, "segment_unmap", COLD, 660, 0x1000 + 400 * MIB)]
    a = pp.analyze_trace(entries, T0, T0 + 100_000, PASS, [], pool_of)
    assert a["events"] == 5 and a["peak"] == 3660 * MIB and a["at_peak"] == {PASS: 3000 * MIB, COLD: 660 * MIB} and a["outside_net"] == 0
    assert a["pools_at_peak"] == {(PASS, "pass pool"): 2620 * MIB, (PASS, "general"): 380 * MIB, (COLD, "general"): 660 * MIB}
    assert "pools_at_peak={pass in pass pool:+2620,0x222 in general:+660,pass in general:+380}" in pp.outside_trace_text(a, PASS, 71, 10387, 1040 * MIB)


def test_what_is_booked_by_the_trace_is_what_it_was():
    """The exchange's room is booked from the first pass on whose trace shows bytes on its streams (formhp_swap_cascade.note_stage_seen). MUTANT (pages count there, too): a server with expandable segments would book it
    after this, and none does today."""
    PASS, SWAP = 0x111, 0x222
    pp.register_side_stream(SWAP)
    try:
        a = pp.analyze_trace([_ev(5, "segment_map", PASS, 4000), _ev(6, "segment_map", SWAP, 300)], T0, T0 + 100_000, PASS, [])
        assert a["at_peak"][SWAP] == 300 * MIB and pp.side_growth_at_peak(a) == 0
        a = pp.analyze_trace([_ev(5, "segment_alloc", PASS, 4000), _ev(6, "segment_alloc", SWAP, 300), _ev(7, "segment_free", SWAP, 300)], T0, T0 + 100_000, PASS, [])
        assert a["at_peak_cut"] == a["at_peak"] == {PASS: 4000 * MIB, SWAP: 300 * MIB} and pp.side_growth_at_peak(a) == 300 * MIB
    finally:
        pp._SIDE_STREAMS.pop(SWAP, None)


def test_stream_labels():
    assert pp.stream_label(5, 5) == "pass" and pp.stream_label(0) == "default" and pp.stream_label(0xabc) == "0xabc"
    pp.name_stream(0xabc, "x.py:1 f <t>")
    assert pp.stream_label(0xabc) == "x.py:1 f <t>"


class _FakeMem:
    def __init__(self):
        self.calls = []
        self.entries = []

    def _record_memory_history(self, enabled="all", **kw):
        self.calls.append((enabled, kw))

    def _snapshot(self):
        return {"segments": [], "device_traces": [list(self.entries)]}


def _fake_torch(mem):
    cuda = types.SimpleNamespace(memory=mem, memory_reserved=lambda: 35000 * MIB, current_device=lambda: 0,
                                 is_current_stream_capturing=lambda: False, Stream=type("S", (), {}))
    return types.SimpleNamespace(cuda=cuda)


def test_trace_lifecycle_records_only_segments_and_logs_once(monkeypatch, caplog):
    mem = _FakeMem()
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(mem))
    pp._ot_start(1024)
    assert not pp._OT["on"] and mem.calls == []                      # below OUTTRACE_MIN_ROWS: nothing recorded
    pp._ot_start(11200)
    assert pp._OT["on"]
    enabled, kw = mem.calls[-1]
    assert enabled == "all" and kw["context"] is None and kw["clear_history"] is True
    assert set(kw["skip_actions"]) == {"alloc", "free_requested", "free_completed", "snapshot"}
    t0 = pp._OT["t0_ns"] // 1000
    pp._OT["stream"] = 0x111                                          # what _stream_routed sets
    pp.note_baton(0)
    pp.note_baton(1)
    pp._ot_pass_end(0, 9)                                             # the routed stream is kept when the scope reads 0
    assert pp._OT["stream"] == 0x111 and pp._OT["id"] == 9
    pp.note_baton(0)                                                  # after the pass: not stamped
    assert len(pp._OT["batons"]) == 2
    mem.entries = [{"action": "segment_alloc", "stream": 0x111, "size": 64 * MIB, "time_us": t0 + 10},
                   {"action": "segment_alloc", "stream": 0x333, "size": 1700 * MIB, "time_us": t0 + 20}, {"action": "segment_map", "stream": 0x333, "size": 100 * MIB, "time_us": t0 + 30, "addr": 77}]
    with caplog.at_level(logging.INFO, logger=pp.__name__):
        txt = pp.outside_trace_finish(1800 * MIB)
    assert txt is not None and "OUTTRACE id=9" in txt and "outside_net_mib=1800" in txt and "pass +64/-0" in txt
    assert mem.calls[-1][0] is None and not pp._OT["on"]              # recording stopped
    assert pp.outside_trace_finish(0) is None                          # once per traced pass
    assert caplog.text.count("OUTTRACE id=9") == 1


def test_after_the_first_passes_of_a_boot_one_in_sixteen_is_traced(monkeypatch):
    """95B, 200k prompt, 24.12.2026: the recording, its snapshot and the garbage collection it set off stood 1.3-6.9 ms in every pause between two pieces."""
    mem = _FakeMem()
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(mem))
    monkeypatch.setattr(pp, "_OT_SEEN", {"passes": 0, "asked": 0})

    def begins():                                                                       # as pass_scope does, inside a kept pool
        if pp._ot_due(False):
            pp._ot_start(8192)

    traced = []
    for n in range(1, 101):
        calls = len(mem.calls)
        begins()
        if pp._OT["on"]:
            traced.append(n)
            pp._ot_pass_end(0, n)
            assert pp.outside_trace_finish(0) is not None
        else:
            assert pp.outside_trace_finish(0) is None and len(mem.calls) == calls      # nothing recorded, nothing read
    assert traced == [*range(1, 9), 16, 32, 48, 64, 80, 96]
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_OUTTRACE_EVERY", "1")                     # every pass, as before
    for n in range(101, 105):
        begins()
        assert pp._OT["on"]
        pp._ot_pass_end(0, n)
        assert pp.outside_trace_finish(0) is not None


def test_trace_switch_off_and_failure_disable(monkeypatch):
    mem = _FakeMem()
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(mem))
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_OUTSIDE_TRACE", "0")
    pp._ot_start(11200)
    assert not pp._OT["on"] and mem.calls == []
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_OUTSIDE_TRACE")
    bad = types.SimpleNamespace(cuda=types.SimpleNamespace(is_current_stream_capturing=lambda: False))  # no allocator history
    monkeypatch.setitem(sys.modules, "torch", bad)
    pp._ot_start(11200)
    assert pp._OT["dead"] and not pp._OT["on"]
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(mem))
    pp._ot_start(11200)
    assert not pp._OT["on"]                                           # off for the boot after a failure


def test_wavefront_stamps_its_baton(monkeypatch):
    from flliper.srt import formhp_pf_overlap as pfo

    got = []
    monkeypatch.setattr(pp, "note_baton", lambda r: got.append(r))
    pp._OT["on"] = False
    pfo._baton(1)
    assert got == []                                                  # untraced: nothing
    pp._OT["on"] = True
    pfo._baton(1)
    assert got == [1]


# ---------------------------------------------------------------------------------------------------------------------------
# KEPT RELEASE CREDIT (INT4 formb230a: the room waited for VRAM the kept pool it would drop holds)
# ---------------------------------------------------------------------------------------------------------------------------
def test_kept_release_credit_counts_the_pool_the_give_back_drops(monkeypatch):
    monkeypatch.setattr(pp, "kept_whole_free_bytes", lambda: 2660 * MIB)   # kept pass pool 2698, 2660 free (wholly free segments)
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_KEPT_RELEASE_CREDIT", raising=False)
    assert cf._kept_release_bytes(2808 * MIB) == 2660 * MIB               # ROOM-HANDBACK residue 2808: the pool's part of it
    assert cf._kept_release_bytes(1000 * MIB) == 1000 * MIB               # never more than the residue (counted once)
    # card free 749 + 2660 > keep 1664: the give-back can now pay the 2400 MiB lend back instead of waiting
    assert 749 * MIB + cf._kept_release_bytes(2808 * MIB) - 1664 * MIB >= 1700 * MIB
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_KEPT_RELEASE_CREDIT", "0")
    assert cf._kept_release_bytes(2808 * MIB) == 0


def test_kept_whole_free_bytes_reads_every_kept_pool():
    class _P:
        def __init__(self, segs):
            self.segs = segs

        def snapshot(self):
            return self.segs

    pp._KEPT["pass"] = _P([{"total_size": 2000 * MIB, "blocks": [{"state": "inactive", "size": 2000 * MIB}]},
                           {"total_size": 698 * MIB, "blocks": [{"state": "active_allocated", "size": 38 * MIB},
                                                                {"state": "inactive", "size": 660 * MIB}]}])
    pp._KEPT["child:x"] = _P([{"total_size": 100 * MIB, "blocks": [{"state": "inactive", "size": 100 * MIB}]}])
    assert pp.kept_whole_free_bytes() == 2100 * MIB
    pp._WIDEN_RET[:] = [0.5]
    assert pp.kept_whole_free_bytes() == 1050 * MIB


def test_which_passes_are_traced(monkeypatch):
    """qwen-1224: the history was read behind EVERY wide pass, 7 ms of the scheduler's thread between two passes of a prompt. A boot's first passes, every pass that begins with an empty pool, the ones behind a
    pass that took more than it was priced at, and a sample of the others -- those hardly ever cut a segment."""
    monkeypatch.setattr(pp, "_OT_SEEN", {"passes": 0, "asked": 0})
    first = [pp._ot_due(False) for _ in range(pp.OUTTRACE_FIRST)]
    assert all(first) and pp.OUTTRACE_FIRST >= 4
    later = [pp._ot_due(False) for _ in range(4 * pp.OUTTRACE_EVERY)]
    assert sum(later) == 4 and all(pp._ot_due(True) for _ in range(20))
    pp._OT_SEEN.update(passes=pp.OUTTRACE_FIRST, asked=pp.OUTTRACE_AFTER)
    assert [pp._ot_due(False) for _ in range(5)] == [True] * pp.OUTTRACE_AFTER + [False] * (5 - pp.OUTTRACE_AFTER)
    src = inspect.getsource(pp)
    assert "if _ot_due(int(before) <= 0):\n        _ot_start(int(rows))" in src
