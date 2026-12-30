"""formhp-pf2-1107 PF2a, the fixed room sized by the window's own price (plan acceptance: ROOM give <= 2.5 GiB, no lease).

First give FLLIPER_FORMHP_PF2_GIVE_MIB (2048); when LAYERPF finds no window in it (``no_window_fits``, ``short_mib`` = what the smallest window was short
of the budget), the room grows ONCE by that much (+ margin, 128 MiB grid) within FLLIPER_FORMHP_PF2_GIVE_MAX_MIB (2560), the window is planned again;
only if it still does not fit (or the ceiling is passed) the lease as before, named FALLBACK. Cases below are the arithmetic and the wiring order
(no bit-equality, no determinism acceptance: the pipeline reorders the summation over micro-batches and cards)."""

from __future__ import annotations

import pathlib

import pytest

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_layerpf as LP
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _no_leak():
    """The hook tests run the real ``chunk_fit_width``: it books module-level flags (the prefill-waiting mark, LAYERPF's forced window). Nothing of
    that may outlive a test (a leaked mark made formhp_chunkfit_1031 red in a combined run)."""
    yield
    LP.clear_force()
    LP.pass_done()
    CF.note_prefill_waiting(False)


def test_regrown_give_is_the_first_give_plus_the_shortfall_on_the_grid():
    assert LP.regrown_give_mib(2048, 100.0) == 2304          # 2048 + 100 + 1 + 64 = 2213 -> 2304
    assert LP.regrown_give_mib(2048, 10.0) == 2176           # 2123 -> 2176
    assert LP.regrown_give_mib(2048, 0.0) is None            # nothing short: no regrow
    assert LP.regrown_give_mib(2048, -5.0) is None


def test_regrow_stops_at_the_ceiling_and_never_goes_down(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2_GIVE_MAX_MIB", "2560")
    assert LP.regrown_give_mib(2048, 400.0) == 2560           # 2513 -> 2560 == ceiling
    assert LP.regrown_give_mib(2048, 500.0) is None           # 2613 -> 2688 > 2560: the lease as before
    monkeypatch.setenv("FLLIPER_FORMHP_PF2_GIVE_MAX_MIB", "1024")
    assert LP.pf2_give_max_mib() == 2048                      # never below the first give
    assert LP.regrown_give_mib(2048, 10.0) is None


def test_chunk_fit_pipeline_regrow_uses_the_last_plans_shortfall():
    fit = CF.ChunkFit.__new__(CF.ChunkFit)
    fit.pf2_short_mib = 0.0
    assert fit.pipeline_regrow(2048 * MIB) is None
    fit.pf2_short_mib = 150.0
    assert fit.pipeline_regrow(2048 * MIB) == 2304 * MIB


def test_virtual_window_resets_and_records_the_shortfall_and_the_hook_regrows_before_the_lease():
    srt = pathlib.Path(CF.__file__).parent
    cf = (srt / "formhp_chunk_fit.py").read_text()
    i = cf.index("    def _virtual_window(")
    body = cf[i: cf.index("    def note_width_physics(", i)]
    assert body.index("self.pf2_short_mib = 0.0") < body.index("if pl.reason == \"no_window_fits\"")
    hk = (srt / "formhp_scheduler_hooks.py").read_text()
    j = hk.index("_pf2_regrow = getattr(fit, \"pipeline_regrow\"")
    seg = hk[j: j + 3500]
    assert seg.index("FORMHP-PF2 REGROW") < seg.index("fit.room(") < seg.index("_vwin(") < seg.index("FORMHP-PF2 FALLBACK")
    assert "fit.pipeline_cap_bytes = None" in seg                # the grown room applies to this pass only


# ---------------------------------------------------------------------------------------------------------- A4: chunk_fit_width really runs
import types  # noqa: E402

from flliper.srt import formhp_room_gate as RG  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as H  # noqa: E402


class _PipeFit:
    """A fit double for ``chunk_fit_width``: ``decide`` = the width WITHOUT a lease, ``pipeline_decide`` the verdict, ``room`` records the cap it ran
    under and 'grows', ``virtual_window`` plans the wavefront (``LP.force``) on the attempt numbers in ``cuts_on``."""

    def __init__(self, use=True, cuts_on=(), short_mib=0.0, give=2048):
        self.cap, self.page = 16384, 64
        self.use, self.cuts_on, self.short_mib0, self.give = use, set(cuts_on), short_mib, give
        self.pipeline_cap_bytes = None
        self.pf2_short_mib = 0.0
        self.last_room_grow = False
        self.room_caps, self.vwin_calls, self.decides, self.held = [], 0, 0, 0

    def decide(self, forward_ct, first_rem=None, more_waiting=False):
        self.decides += 1
        return 64 if not self.room_caps else 2300

    def pipeline_decide(self, rows, first_rem, more_waiting=False, decode_live=False):
        self.pipeline_cap_bytes = None
        v = LP.PipelineVerdict(self.use, "pipeline_beats_lease" if self.use else "gain_below_min", give_mib=self.give, rows_nolease=rows)
        if self.use:
            self.pipeline_cap_bytes = self.give * MIB
        return v

    def room(self, rows_fit, remaining, decoding=False, **_f):
        cap = None if self.pipeline_cap_bytes is None else int(self.pipeline_cap_bytes) // MIB
        self.room_caps.append(cap)
        target = 9999 if cap is None else cap          # the lease asks for far more than the fixed room
        self.last_room_grow = target > self.held        # a room only GROWS when it asks beyond what it holds
        self.held = max(self.held, target)

    def distinct_caps(self):
        out = []
        for c in self.room_caps:
            if not out or out[-1] != c:
                out.append(c)
        return out

    def virtual_window(self, rows, first_rem, more_waiting=False):
        self.vwin_calls += 1
        LP.clear_force()
        self.pf2_short_mib = self.short_mib0 if self.vwin_calls not in self.cuts_on else 0.0
        if self.vwin_calls in self.cuts_on:
            LP.force(8192, 2)
            return 8192
        return rows

    def pipeline_regrow(self, cap_bytes):
        g = LP.regrown_give_mib(int(cap_bytes) // MIB, self.pf2_short_mib)
        return None if g is None else g * MIB


def _run_hook(monkeypatch, fit, remaining=24171):
    grows = []
    monkeypatch.setattr(RG, "note_grow", lambda gate, subjects: grows.append(list(subjects)))
    req = types.SimpleNamespace(origin_input_ids=list(range(remaining)), prefix_indices=[])
    sched = types.SimpleNamespace(_formhp_chunk_fit=fit, forward_ct=7, chunked_req=req, waiting_queue=[], page_size=64)
    LP.clear_force()
    width = H.chunk_fit_width(sched, 16384)
    LP.clear_force()
    return width, grows


def test_hook_pipeline_cut_in_the_fixed_room_no_regrow_no_fallback(monkeypatch, caplog):
    import logging

    fit = _PipeFit(cuts_on={1})
    with caplog.at_level(logging.INFO):
        width, grows = _run_hook(monkeypatch, fit)
    assert width == 8192 and fit.distinct_caps() == [2048] and fit.pipeline_cap_bytes is None  # one capped room, the cap gone after the pass
    assert fit.vwin_calls == 1 and not any("REGROW" in m or "FALLBACK" in m for m in caplog.messages)
    assert len(grows) == 1                                  # the room that grew booked its pair memo once


def test_hook_regrow_once_then_the_window_is_planned_again(monkeypatch, caplog):
    import logging

    fit = _PipeFit(cuts_on={2}, short_mib=150.0)
    with caplog.at_level(logging.INFO):
        width, grows = _run_hook(monkeypatch, fit)
    assert width == 8192 and fit.distinct_caps() == [2048, 2304] and fit.vwin_calls == 2   # the grown room (first give + 150 + margin), then the plan again
    assert any("FORMHP-PF2 REGROW fixed room 2048 -> 2304 MiB" in m for m in caplog.messages) and not any("FALLBACK" in m for m in caplog.messages)
    assert fit.pipeline_cap_bytes is None
    assert len(grows) == 2                                  # A5: the grown room books its subjects too


def test_hook_fallback_leases_once_with_the_cap_gone(monkeypatch, caplog):
    import logging

    fit = _PipeFit(cuts_on=(), short_mib=900.0)             # 900 MiB short: beyond the 2560 ceiling -> no regrow
    with caplog.at_level(logging.INFO):
        width, grows = _run_hook(monkeypatch, fit)
    assert fit.distinct_caps() == [2048, None] and fit.pipeline_cap_bytes is None   # the lease runs UNCAPPED, once
    assert any("FORMHP-PF2 FALLBACK reason=no_window_in_fixed_room" in m for m in caplog.messages) and not any("REGROW" in m for m in caplog.messages)
    assert len(grows) == 2                                  # A5: the lease the fallback takes books its subjects as well
    fit2 = _PipeFit(cuts_on=(), short_mib=150.0)            # a regrow that does not help either: capped, grown, then ONE lease
    with caplog.at_level(logging.INFO):
        _run_hook(monkeypatch, fit2)
    assert fit2.distinct_caps() == [2048, 2304, None] and fit2.pipeline_cap_bytes is None


def test_hook_no_pipeline_is_the_old_path(monkeypatch):
    fit = _PipeFit(use=False)
    width, grows = _run_hook(monkeypatch, fit)
    assert fit.distinct_caps() == [None] and fit.vwin_calls == 1 and fit.pipeline_cap_bytes is None
