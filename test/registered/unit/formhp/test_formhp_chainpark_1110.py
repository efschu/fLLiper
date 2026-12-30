# SPDX-License-Identifier: Apache-2.0
"""formhp-chainpark-1110: a PARKED pass admits no fresh request and never reports an unchecked width (CPU only, plain pytest, never -n).

230 7xc3 (desk/formhp-7xc-1109, boot ...1110_005758, 10.11.) died with an OOM in ``in_proj_qkvz`` of a pass NOBODY priced:
``FORMHP-PFGAP pass=456 rows=15761 chunked=0 fit_ms=0.0 room_ms=0.0``. Cause: formhp-raumopfer-1109 R4 (CHAINHOLD) parks the running continuation in place while a
room lend's victims move; ``chunk_fit_width`` returned the RAW cap 16384 in a parked pass (no decide, no room), the adder parked the continuation with 0 tokens and then took a
fresh 15761-row request WHOLE (it fits 16384, so it was not a "second continuation" either).

Pinned:
  * the adder: park on + a waiting request of 15761 rows at rem_chunk_tokens=16384 -> refused, gate ``chain_park``, nothing added, counted + one line; park off = the old path;
    the parked CONTINUATION itself stays parked in place (add_chunked_req unchanged);
  * the width a parked pass reports: the chain's last decided width (``ChunkFit.last_width``), at most the raw cap, never 0, never the raw cap when a narrower width was decided;
  * ``chunk_fit_width`` ends by recording ``fit.last_width`` (source pin: the full path's last statement before the return);
  * FORMHP-PFGAP UNPRICED: an extend pass with rows > 0 and no CHUNK-FIT decision is named (1st and every 64th) and counted; a priced pass, a rows=0 pass and a host
    without a ChunkFit are quiet; the emit path carries it.
"""

from __future__ import annotations

import inspect
import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_pfgap as G  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFGAP", raising=False)
    hooks.HAUS_CHAIN.update(park=False, hold_ms=[], lines=0, refused=0)
    getattr(G, "UNPRICED", {}).update(n=0, rows=0, lines=0)   # (getattr: the tests run red, not erroring, against the code before the fix)
    yield
    hooks.HAUS_CHAIN.update(park=False, hold_ms=[], lines=0, refused=0)
    getattr(G, "UNPRICED", {}).update(n=0, rows=0, lines=0)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the adder: a parked pass admits nothing fresh
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Fresh:
    """The 7xc3 request: eff2827, 15761 uncached rows, waiting."""

    def __init__(self, rid="eff2827", rows=15761):
        self.rid = rid
        self.rows = rows
        self.prefix_indices = []


def _adder(**over):
    from flliper.srt.managers.schedule_policy import PrefillAdder

    ad = types.SimpleNamespace(rem_chunk_tokens=16384, can_run_list=[], prefill_spill_deep_taken=False)
    ad._refuse = types.MethodType(PrefillAdder._refuse, ad)
    for k, v in over.items():
        setattr(ad, k, v)
    return ad


def test_a_parked_pass_refuses_a_fresh_15761_row_request_with_gate_chain_park(caplog):
    from flliper.srt.managers.schedule_policy import AddReqResult, PrefillAdder
    from flliper.srt.pdflip import d_admit_refusal as dar

    hooks.HAUS_CHAIN["park"] = True                       # the continuation parks in place (haus_wait_pending / haus_room_wait)
    ad = _adder()
    req = _Fresh()
    with caplog.at_level(logging.INFO, logger=hooks.logger.name):
        res = PrefillAdder.add_one_req(ad, req, truncation_align_size=None)
    assert res == AddReqResult.OTHER, "refused, the loop goes on (the same kind of return as second_continuation_chunked)"
    assert ad.can_run_list == [], "nothing was taken: a width nobody priced admits no request"
    stamp = getattr(ad, dar.STAMP_ATTR)
    assert stamp is not None and stamp[0] == "eff2827" and stamp[1] == "chain_park"
    assert hooks.HAUS_CHAIN["refused"] == 1
    assert any("FORMHP-CHAINPARK refused fresh rid=eff2827 n=1" in r.getMessage() for r in caplog.records)


def test_every_waiting_request_of_the_parked_pass_is_refused_and_counted_the_line_is_the_1st_and_64th(caplog):
    from flliper.srt.managers.schedule_policy import AddReqResult, PrefillAdder

    hooks.HAUS_CHAIN["park"] = True
    ad = _adder()
    with caplog.at_level(logging.INFO, logger=hooks.logger.name):
        for i in range(130):
            assert PrefillAdder.add_one_req(ad, _Fresh(rid=f"r{i}", rows=100), None) == AddReqResult.OTHER
    assert hooks.HAUS_CHAIN["refused"] == 130 and ad.can_run_list == []
    lines = [r.getMessage() for r in caplog.records if "FORMHP-CHAINPARK" in r.getMessage()]
    assert len(lines) == 3 and " n=1:" in lines[0] and " n=64:" in lines[1] and " n=128:" in lines[2]


def test_without_the_park_flag_the_gate_does_not_fire():
    """Negative control: the park gate is exactly the park flag. Off, the adder runs its old path -- here the first old gate (spill_deep_taken) answers."""
    from flliper.srt.managers.schedule_policy import AddReqResult, PrefillAdder
    from flliper.srt.pdflip import d_admit_refusal as dar

    hooks.HAUS_CHAIN["park"] = False
    ad = _adder(prefill_spill_deep_taken=True)
    assert PrefillAdder.add_one_req(ad, _Fresh(), None) == AddReqResult.OTHER
    assert getattr(ad, dar.STAMP_ATTR)[1] == "spill_deep_taken" and hooks.HAUS_CHAIN["refused"] == 0


def test_the_parked_continuation_itself_stays_parked_in_place():
    from flliper.srt.managers.schedule_policy import PrefillAdder

    class _Req:
        def __init__(self):
            self.prefix_indices = list(range(5))
            self.extend_range = types.SimpleNamespace(start=0, end=9)

        def set_extend_range(self, a, b):
            self.extend_range = types.SimpleNamespace(start=a, end=b)

    hooks.HAUS_CHAIN["park"] = True
    r = _Req()
    ad = types.SimpleNamespace(scheduled_extent_for=lambda x: None, _pdflip_lane_hold_chunked=lambda x: False)
    assert PrefillAdder.add_chunked_req(ad, r) is r and r.extend_range.start == r.extend_range.end == 5


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the width a parked pass reports
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _sched(last=64, page=64, fit=True):
    s = types.SimpleNamespace(page_size=page, chunked_req=object())
    if fit:
        s._formhp_chunk_fit = types.SimpleNamespace(last_width=last)
    return s


def test_a_parked_pass_reports_the_chains_last_decided_width_never_the_raw_cap():
    hooks.HAUS_CHAIN["park"] = True
    assert hooks.chunk_fit_width(_sched(last=64), 16384) == 64, "7xc3: the refusal's pass decided 64 rows; the parked pass said 16384 (unchecked)"
    assert hooks.park_width(_sched(last=4096), 16384) == 4096


def test_the_width_never_exceeds_the_raw_cap_and_is_never_zero():
    hooks.HAUS_CHAIN["park"] = True
    assert hooks.chunk_fit_width(_sched(last=20000), 16384) == 16384, "a decided width above today's cap: the cap"
    for raw in (16384, 64, 0):
        for s in (_sched(last=0), _sched(fit=False), _sched(last=64)):
            w = hooks.chunk_fit_width(s, raw)
            assert w > 0, "0 = chunking OFF in the scheduler: the whole request would go unpriced"
    assert hooks.chunk_fit_width(_sched(last=0), 16384) == 64, "never decided: one page (the parked continuation takes no tokens; a fresh request is refused)"
    assert hooks.chunk_fit_width(_sched(fit=False, page=64), 16384) == 64


def test_chunk_fit_width_records_the_final_width_before_it_returns():
    src = inspect.getsource(hooks.chunk_fit_width)
    tail = src[src.rindex("fit.last_width = "):]
    assert tail.startswith("fit.last_width = int(chunked_prefill_size)") and tail.rstrip().endswith("return chunked_prefill_size")
    # only a PF2b episode changes the rows a pass takes after that (its blocks are whole); the decided, priced width stays the recorded one
    later = [ln.strip() for ln in tail.splitlines()[1:] if "chunked_prefill_size = " in ln]
    assert later and all(ln.startswith("chunked_prefill_size = int(_pf2b_x.") for ln in later), later
    assert "return chunked_prefill_size   #" not in src, "the early park return no longer hands back the raw width"
    assert "return park_width(self, chunked_prefill_size)" in src


def test_chunkfit_has_the_last_width_field():
    from flliper.srt.formhp_chunk_fit import ChunkFit

    assert ChunkFit(16384, 64).last_width == 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# FORMHP-PFGAP UNPRICED
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _host():
    return types.SimpleNamespace(chunked_req=None, _formhp_chunk_fit=types.SimpleNamespace(last_width=64))


def test_an_extend_pass_without_a_fit_decision_is_named_with_the_reason(caplog):
    hooks.HAUS_CHAIN["park"] = True
    req = _Fresh()
    with caplog.at_level(logging.WARNING, logger=G.logger.name):
        line = G.note_unpriced(_host(), {"tick": 1.0}, 15761, [req])
    assert line is not None and line.startswith("FORMHP-PFGAP UNPRICED rows=15761 reqs=1 first=eff2827 why=chain_park park=1 room_ran=0 n=1 rows_sum=15761")
    assert G.UNPRICED["n"] == 1 and G.UNPRICED["rows"] == 15761
    assert any("FORMHP-PFGAP UNPRICED" in r.getMessage() for r in caplog.records)
    hooks.HAUS_CHAIN["park"] = False
    line2 = G.note_unpriced(_host(), {}, 4096, [])
    assert line2 is None and G.UNPRICED["n"] == 2, "the 2nd is counted, not said"


def test_the_reason_is_fit_not_run_without_the_park():
    line = G.note_unpriced(_host(), {}, 8192, [_Fresh()])
    assert "why=fit_not_run park=0" in line


def test_said_the_1st_and_every_64th_counted_always():
    said = [G.note_unpriced(_host(), {}, 10, []) for _ in range(130)]
    assert G.UNPRICED["n"] == 130 and G.UNPRICED["rows"] == 1300 and G.UNPRICED["lines"] == 3
    assert [i + 1 for i, x in enumerate(said) if x] == [1, 64, 128]


def test_priced_passes_empty_passes_and_hosts_without_a_chunkfit_are_quiet():
    assert G.note_unpriced(_host(), {"fit": 0.0}, 15761, []) is None, "the fit span is present (CHUNK-FIT ran)"
    assert G.note_unpriced(_host(), {}, 0, []) is None
    assert G.note_unpriced(types.SimpleNamespace(chunked_req=None), {}, 15761, []) is None, "no ChunkFit on this host: no Form B width decision exists"
    assert G.UNPRICED["n"] == 0


def test_the_emit_path_carries_the_line(caplog):
    """The pass of 7xc3 as the log wrote it: rows=15761, fit/room never ran."""
    hooks.HAUS_CHAIN["park"] = True
    fm = types.SimpleNamespace(is_extend=lambda: True)
    req = _Fresh()
    batch = types.SimpleNamespace(forward_mode=fm, reqs=[req], extend_num_tokens=15761)
    G.begin()
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        line = G.emit(_host(), batch, 5.0)
    assert line is not None and line.startswith("FORMHP-PFGAP pass=") and "fit_ms=0.0 room_ms=0.0" in line
    msgs = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("FORMHP-PFGAP UNPRICED rows=15761") and "why=chain_park" in m for m in msgs)
    assert G.UNPRICED["n"] == 1


def test_a_priced_pass_through_emit_says_no_unpriced(caplog):
    fm = types.SimpleNamespace(is_extend=lambda: True)
    batch = types.SimpleNamespace(forward_mode=fm, reqs=[_Fresh()], extend_num_tokens=4096)
    G.begin()
    G.add("fit", 1.0)
    G.add("room", 2.0)
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        assert G.emit(_host(), batch, 5.0) is not None
    assert not any("UNPRICED" in r.getMessage() for r in caplog.records) and G.UNPRICED["n"] == 0
