# SPDX-License-Identifier: Apache-2.0
"""formhp-pfgaps-1029 FORMHP-PFGAP: the Form B host's prefill-pass split (log only). CPU only, plain pytest, never -n.

formb183l (``boot_..._f49a81e1a6_1029_065234.D.log``): the latte 32k rep1's first chunk iteration spent sched_ms=612.9 before its
run (KV-WAIT 390 ms), the next chunks 202 / ~259 ms of scheduler time each -- no instrument named the rest.
"""

from __future__ import annotations

import os
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_pfgap as G  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _batch(extend=True, rows=16384, reqs=()):
    fm = types.SimpleNamespace(is_extend=lambda: extend)
    return types.SimpleNamespace(forward_mode=fm, reqs=list(reqs), extend_num_tokens=rows)


def test_one_line_per_prefill_pass_with_the_named_spans(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFGAP", raising=False)
    now = time.perf_counter()
    req = types.SimpleNamespace(rid="a2df", time_stats=types.SimpleNamespace(wait_queue_entry_time=now - 0.5,
                                                                             scheduler_recv_time=now - 0.6,
                                                                             created_time=now - 0.7))
    G.begin()
    G.add("tick", 3.0)
    G.add("fit", 1.0)
    G.add("room", 400.0)
    G.add("grow", 390.0)
    G.add("prep", 60.0)
    line = G.emit(types.SimpleNamespace(chunked_req=req), _batch(reqs=[req]), 612.9)
    assert line is not None and line.startswith("FORMHP-PFGAP pass=")
    assert "rows=16384 reqs=1 first=a2df chunked=1 sched_ms=612.9" in line
    assert "room_ms=400.0" in line and "grow_ms=390.0" in line
    assert "other_ms=148.9" in line  # 612.9 - (3 + 1 + 400 + 60): the grow is inside the room
    assert "recv_ms=100.0" in line and "queue_ms=5" in line
    assert "intake_ms=100.0" in line      # nemochonk-1222: what lies between the two, in neither of them


def test_the_intake_is_named_for_a_first_pass_and_a_continuation_not_for_a_request_put_back():
    """nemochonk-1222 (v100): scheduler recv -> queue entry. 7 turns of c11 at 446-549k tokens spent 103-139 ms there, and no field had them."""
    now = time.perf_counter()

    def clock(**t):
        text = G._req_clock(types.SimpleNamespace(time_stats=types.SimpleNamespace(**{k: now - v for k, v in t.items()})), now)
        return dict(f.split("=") for f in text.split())

    first = clock(created_time=1.0, scheduler_recv_time=0.8, wait_queue_entry_time=0.68)
    assert (first["recv_ms"], first["intake_ms"]) == ("200.0", "120.0") and float(first["queue_ms"]) >= 680.0
    more = clock(created_time=9.0, scheduler_recv_time=8.8, wait_queue_entry_time=8.7, forward_entry_time=8.6)       # its second chunk
    assert more["intake_ms"] == "100.0" and float(more["run_ms"]) >= 8600.0
    back = clock(created_time=9.0, scheduler_recv_time=8.8, wait_queue_entry_time=2.0, forward_entry_time=8.6)       # retracted, queued again
    assert back["intake_ms"] == "-"
    assert clock(created_time=1.0, wait_queue_entry_time=0.5)["intake_ms"] == "-"                                    # no stamp, no number
    assert G._req_clock(types.SimpleNamespace(), now) == "queue_ms=- recv_ms=- intake_ms=-"


def test_decode_passes_and_no_pass_are_quiet(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFGAP", raising=False)
    G.begin()
    assert G.emit(types.SimpleNamespace(chunked_req=None), _batch(extend=False), 10.0) is None
    assert G.emit(types.SimpleNamespace(chunked_req=None), _batch(), 10.0) is None  # the pass was closed already
    G.add("tick", 1.0)  # no pass in flight: ignored
    G.begin()
    assert G.emit(types.SimpleNamespace(chunked_req=None), None, 10.0) is None


def test_switch_off_is_quiet(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFGAP", "0")
    G.begin()
    assert G.emit(types.SimpleNamespace(chunked_req=None), _batch(), 10.0) is None


def test_the_scheduler_and_the_hooks_carry_the_spans():
    import inspect

    from flliper.srt import formhp_scheduler_hooks as H
    from flliper.srt.managers import scheduler as S

    src = inspect.getsource(S)
    assert "_formhp_pfgap.begin(self)" in src and "_formhp_pfgap.emit(self, batch" in src
    assert '_formhp_pfgap.span("tick"' in src and '_formhp_pfgap.span("prep"' in src
    hs = inspect.getsource(H.chunk_fit_width)
    assert '_pfgap.span("fit"' in hs and '_pfgap.span("room"' in hs and '_pfgap.span("refit"' in hs
