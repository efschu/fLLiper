"""S-E1 (Zielbild entkopplung-zielbild-1107.md, Freigabe 07.11.) part A: the measurement tasks as instruments + confirmation tests.

  M-a  does a stop_id end and the Python finish end the same request twice?  No: a boundary bit that is pending when the gate ends the run for another
       reason is cleared with that run (RunDriver._end) and counted (``stale_events``); the next run starts clean.
  M-b  pass_ms per end reason: ``FORMHP-CXXRUN RUNGAP-WHY`` (the pass by its marks per reason).
  M-c  the V100 peer keeps no row state: the rows of a window come from the header (soft ROWS -> graph of that row count), the host's decode buckets
       cover every row count.  (A bit-equality run of the V100 partial needs the cards: devtools/decodeown_dead_row_cost.py runs on the 5090 only.)
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import logging
import os
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001 -- bare checkout
    pass


def _load_s2s3():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "test_formhp_cxxrun_s2s3_1105.py")
    spec = importlib.util.spec_from_file_location("_s2s3_helpers", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_s2s3_helpers"] = mod
    spec.loader.exec_module(mod)
    return mod


H = _load_s2s3()


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    rs.reset_for_tests()
    yield
    rr.reset_for_tests()
    rs.reset_for_tests()


# --------------------------------------------------------------------------------------------------------------------------------- M-a
def test_stop_id_end_then_python_finish_bit_is_one_end_not_two(L):
    ref = H.ref_streams(12)
    stop = ref[0][3]   # the 4th committed token of row 0 (value: the gate sees it when it issues round k + lag)
    c = H.Card(L)
    seen = []
    try:
        drv = rr.RunDriver(c.eng, c.ring, rows=H.ROWS, block=H.BLOCK, on_round=lambda o: None, L=L)
        drv.install(0, c.body)
        drv.set_stop_ids([stop])

        def on_round(o):
            seen.append(o.round)
            toks = o.tokens.tolist()
            com = o.commit.tolist()
            if any(stop in toks[r * H.BLOCK: r * H.BLOCK + com[r]] for r in range(H.ROWS)):
                drv.request("finish")   # what SchedRun._consume does for a request that became finished

        drv.on_round = on_round
        assert drv.start(0, 10, grant=40)
        # no polling until the engine ended by itself (stop id in the lagged slot): the consumer then meets the finished request INSIDE _end
        end = drv.finish()
        assert end.why == "stop_id", (end.why, end.events)
        assert drv.stale_events.get("stop_id") == 1 and drv.stale_by_event.get("finish") == 1, (drv.stale_events, drv.stale_by_event)
        assert end.events == []          # the stale bit is no reason of this end
        # the next run starts clean: it is NOT ended at round 0 by the leftover bit, it runs to its grant
        drv.set_stop_ids([])
        assert drv.start(0, end.next_round, grant=6)
        end2 = drv.finish()
        assert end2.why == "grant" and end2.rounds == 6, (end2.why, end2.rounds)
        assert not drv.stale_events.get("grant")
    finally:
        c.close()


# --------------------------------------------------------------------------------------------------------------------------------- M-b
def test_rungap_why_line_names_the_pass_marks_per_end_reason(caplog):
    caplog.set_level(logging.INFO)
    g = rs.RunGap()
    # rows: (why, drain, end, proc, pass, start)
    g.rows = [("new_request", 18.0, 1.0, 0.4, 40.0, 3.0), ("new_request", 18.0, 1.0, 0.4, 60.0, 3.0), ("stop_id", 18.0, 1.0, 0.4, 150.0, 3.0),
              ("finish", 18.0, 1.0, 0.4, 3.0, 3.0)]
    g.ex = [(2.0, {"sched": 30.0, "s_admit": 25.0, "s_tick": 3.0, "side": 0.05}), (2.0, {"sched": 50.0, "s_admit": 40.0, "s_tick": 4.0}),
            (2.0, {"sched": 140.0, "s_admit": 20.0, "s_tick": 5.0, "s_decode": 100.0}), (2.0, {"sched": 2.0, "s_tick": 1.0})]
    g.emit()
    why = [m for m in caplog.messages if "RUNGAP-WHY" in m]
    assert len(why) == 1
    m = why[0]
    assert "new_request:2[pass=60.0" in m and "stop_id:1[pass=150.0" in m and "finish:1[pass=3.0" in m
    assert "s_decode=100.0" in m.split("stop_id:1")[1].split("]")[0]
    assert "s_admit=40.0" in m.split("new_request:2")[1].split("]")[0]


# --------------------------------------------------------------------------------------------------------------------------------- M-c
def test_v100_peer_follows_the_header_rows_and_keeps_no_row_state():
    pytest.importorskip("flliper.srt.layers.moe.formhp_v100_peer")
    import flliper.srt.layers.moe.formhp_v100_peer as vp

    cls = next((o for o in vars(vp).values() if inspect.isclass(o) and hasattr(o, "_serve_loop")), None)
    assert cls is not None
    src = textwrap.dedent(inspect.getsource(cls._serve_loop))
    fn = ast.parse(src).body[0]
    local_assigns = {t.id for n in ast.walk(fn) if isinstance(n, ast.Assign) for t in ast.walk(n) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)}
    # the loop's only per-round state: the round counter and the row count of the graph (plus the instrument locals); nothing indexed by request / row
    forbidden = {"req", "reqs", "rid", "row_state", "batch", "slots_by_row", "row_meta"}
    assert not (local_assigns & forbidden), local_assigns & forbidden
    # the rows change ONLY through the header: soft ROWS decline + the header's row count must be a captured graph
    assert "code == K.soft_rows and hdr_rows in self.graphs" in src and "rows = hdr_rows" in src
    assert src.count("rows = ") >= 2
    # every other write of ``rows`` is the initial minimum of the graphs
    assigns = [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "rows" for t in n.targets)]
    assert len(assigns) == 1   # the loop-local rows= is the header one; the tuple init is a separate Assign target


def test_v100_host_decode_buckets_cover_every_row_count():
    from flliper.srt.layers.moe import formhp_v100_host as vh

    for hi in (1, 6, 8, 33):
        got = vh.decode_buckets_for(hi)
        assert list(got) == list(range(1, min(hi, vh.MAX_DECODE_BUCKET) + 1)), (hi, got)
