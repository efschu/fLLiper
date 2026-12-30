# SPDX-License-Identifier: Apache-2.0
"""formhp-pfpause-1104 FORMHP-PFPAUSE (plan v6 rank 6 follow-up, review pfpause-1104): the scheduler-thread line that
closes the window between two prefill passes into named pieces (boot sw311040758_471ffa260e_1104_075820: the pause is the
largest per-pass item, mean 3036 ms against a ~970 ms forward; the Basalt deadline promises ~0.5 s).

(1) The cycle closes over iterations minus their result part plus the res_* parts and running_ms; rest_ms is the tiling
    identity (rounding only). (2) Iterations file under their batch kind; the RESULT of a processed batch files under the
    PROCESSED batch's kind: the extend -> decode sequence keeps the chunk's forward wait in res_extend_ms, out of dec_ms
    (overlap loop: decode iterations pop the extend's result). (3) First extend opens the window, returns None; queue_ms /
    deadline_ms show the waiting request and pdconc; off: FLLIPER_FORMHP_PFPAUSE=0 keeps quiet. CPU only; real module
    functions."""

from __future__ import annotations

import time

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from flliper.srt import formhp_pfpause as PF  # noqa: E402


class FM:
    def __init__(self, kind):
        self.kind = kind

    def is_extend(self):
        return self.kind == "extend"

    def is_decode(self):
        return self.kind == "decode"


class Batch:
    def __init__(self, kind, rows=64, reqs=()):
        self.forward_mode = FM(kind) if kind is not None else None
        self.extend_num_tokens = rows
        self.reqs = list(reqs)


def _reset():
    PF._P.update({"t": None, "kind": None, "t_ref": None, "rows": None, "sched": None, "n": 0, "res_in": 0.0})
    for k in PF._KINDS:
        PF._P[k] = 0
        PF._P[f"{k}_ms"] = 0.0
    for k in PF._RESK:
        PF._P[f"{k}_ms"] = 0.0


def _iteration(kind, ms, rows=64, reqs=()):
    b = None if kind is None else Batch(kind, rows=rows, reqs=reqs)
    PF.begin()
    PF.observe(b, ms)
    return PF.emit(None, b, ms)


def _fields(line):
    return dict(kv.split("=", 1) for kv in line.split(" (")[0].split()[1:])


def test_first_extend_opens_the_window():
    _reset()
    assert _iteration("extend", 2.0) is None
    assert PF._P["t_ref"] is not None


def test_cycle_closes_into_pieces_identity_only():
    _reset()
    _iteration("extend", 2.0)
    for k in ("decode", "decode", "decode", None):
        _iteration(k, 1.0)
        time.sleep(0.002)
    line = _iteration("extend", 3.0)
    assert line is not None and line.startswith("FORMHP-PFPAUSE")
    f = _fields(line)
    cycle = float(f["cycle_ms"])
    summed = sum(float(f[k]) for k in ("dec_ms", "idle_ms", "other_ms", "extend_ms",
                                       "res_extend_ms", "res_decode_ms", "res_other_ms", "running_ms"))
    assert cycle > 0
    assert abs(cycle - summed) <= max(1.0, 0.1 * cycle)  # identity: rounding only
    assert abs(float(f["rest_ms"]) - (cycle - summed)) < 0.11
    assert int(f["dec_iters"]) == 3
    assert int(f["idle_iters"]) == 1


def test_extend_result_waits_land_in_res_not_in_decode():
    """Overlap sequence: extend planned+launched (window 1), its result popped inside the NEXT decode iteration
    (window 2). The chunk's ~forward wait must show up in res_extend_ms, not in dec_ms."""
    _reset()
    _iteration("extend", 2.0)                        # window 1: planning of the chunk
    PF.begin()                                        # window 2 begins (decode iteration)
    PF.observe(Batch("decode"), 1.0)
    t0 = time.perf_counter()                          # the pop of the EXTEND's result, inside window 2
    time.sleep(0.03)
    PF.note_result(Batch("extend"), (time.perf_counter() - t0) * 1e3)
    time.sleep(0.005)
    PF.begin()                                        # window 3 closes window 2
    line = PF.emit(None, Batch("extend", rows=8), 1.0)
    assert line is not None
    f = _fields(line)
    assert float(f["res_extend_ms"]) >= 25.0          # the pop's wait is the extend's, named so
    assert float(f["dec_ms"]) < float(f["res_extend_ms"])  # it did NOT fall into the decode round
    assert float(f["res_decode_ms"]) == 0.0


def test_queue_and_deadline_context_fields():
    import types

    class Req:
        def __init__(self):
            self.rid = "r"
            self.time_stats = types.SimpleNamespace(wait_queue_entry_time=time.perf_counter() - 0.25)

    _reset()
    _iteration("extend", 1.0)
    line = _iteration("extend", 1.0, rows=16, reqs=(Req(),))
    assert line is not None
    f = _fields(line)
    assert "queue_ms=" in line and float(f["queue_ms"]) >= 200.0
    assert "deadline_ms=" in line and "bound_ms=" in line
    assert f["rows"] == "16" and f["prev_rows"] == "64"


def test_off_switch_keeps_quiet(monkeypatch):
    _reset()
    monkeypatch.setenv("FLLIPER_FORMHP_PFPAUSE", "0")
    assert PF.on() is False
    _iteration("extend", 1.0)
    assert _iteration("extend", 1.0) is None
