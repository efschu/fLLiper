# SPDX-License-Identifier: Apache-2.0
"""loads-reqs (21.12.2026: the values of each running request in /v1/loads, for the decode and the accept per seat in the displays):
LoadSnapshot.requests (include "reqs", part of "all") -- per request of the running batch ("decode") and the prefill being chunked ("prefill"):
rid, phase, prompt, cached, prefilled, out, verify_ct, correct, limit; integers and text only; at most max_running_requests of the batch plus
the prefill one; never raises (None leaves the section out). GET /v1/loads writes no access line.

Pinned: two snapshots while two requests decode -- out and verify_ct grow, the prefill's progress is its done prefix; json.dumps(allow_nan=False)
of the dict and the msgpack round trip of the SHM wire go; "reqs" selects the section, "core" leaves it out; an error leaves it out and the rest
stays; the batch is capped; the access filter drops GET /v1/loads (any query) and passes every other path / method. MUTANTS caught: the decode
progress not the prompt, the cap left out, the filter on every path. CPU only."""
from __future__ import annotations

import inspect
import json
import logging
import os
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.managers import load_snapshot as ls  # noqa: E402
from flliper.srt.managers.scheduler_components import load_inquirer as li  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _req(rid, prompt, out, ver, cor, cached=0, done=None, limit=400):
    return types.SimpleNamespace(rid=rid, origin_input_ids=list(range(prompt)), output_ids=list(range(out)), spec_verify_ct=ver,
                                 spec_num_correct_drafts=cor, cached_tokens=cached, sampling_params=types.SimpleNamespace(max_new_tokens=limit),
                                 prefix_indices=list(range(done if done is not None else prompt)))


def _inq(reqs, chunked=None, cap=8, fn=None):
    s = types.SimpleNamespace(get_running_batch=lambda: types.SimpleNamespace(reqs=reqs), get_chunked_req=lambda: chunked,
                              effective_max_running_requests=lambda: cap)
    return (fn or li.SchedulerLoadInquirer._req_loads)(s)


def test_two_snapshots_while_two_requests_decode_grow_and_the_prefill_shows_its_progress():
    a, b = _req("r-a", 58000, 10, 4, 9, cached=1200), _req("r-b", 300, 120, 50, 110)
    pf = _req("r-p", 200000, 0, 0, 0, done=16384)
    s1 = _inq([a, b], pf)
    a.output_ids += [0] * 30
    a.spec_verify_ct += 12
    a.spec_num_correct_drafts += 25
    s2 = _inq([a, b], pf)
    assert [r.rid for r in s1] == ["r-a", "r-b", "r-p"] and [r.phase for r in s1] == ["decode", "decode", "prefill"]
    assert (s1[0].prompt, s1[0].cached, s1[0].prefilled, s1[0].out, s1[0].verify_ct, s1[0].correct, s1[0].limit) == (58000, 1200, 58000, 10, 4, 9, 400)
    assert s2[0].out == 40 and s2[0].verify_ct == 16 and s2[0].correct == 34 and s2[1] == s1[1]
    assert (s1[2].prompt, s1[2].prefilled, s1[2].out) == (200000, 16384, 0)
    snap = ls.LoadSnapshot(timestamp=1.0, num_running_reqs=2, requests=s2)
    d = snap.to_dict()
    json.dumps(d, allow_nan=False)
    assert d["requests"][0] == {"rid": "r-a", "phase": "decode", "prompt": 58000, "cached": 1200, "prefilled": 58000, "out": 40, "verify_ct": 16,
                                "correct": 34, "limit": 400}
    assert "requests" in snap.to_dict({"reqs"}) and "requests" not in snap.to_dict({"core"}) and "requests" not in snap.to_dict({"queues"})
    back = ls.snapshot_decoder.decode(ls.snapshot_encoder.encode(snap))        # the SHM / zmq wire
    assert back.requests == s2


def test_the_batch_is_capped_the_prefill_comes_once_and_an_error_leaves_the_section_out():
    reqs = [_req(f"r{i}", 10, 1, 0, 0) for i in range(12)]
    assert len(_inq(reqs, None, cap=8)) == 8
    assert [r.rid for r in _inq(reqs[:2], reqs[1], cap=8)] == ["r0", "r1"]     # the chunked request already in the batch: once
    s = types.SimpleNamespace(get_running_batch=lambda: (_ for _ in ()).throw(RuntimeError("boom")), get_chunked_req=lambda: None,
                              effective_max_running_requests=lambda: 8)
    assert li.SchedulerLoadInquirer._req_loads(s) is None
    assert "requests" not in ls.LoadSnapshot(timestamp=1.0).to_dict()


def _rec(method, path):
    return logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d', ("127.0.0.1:5", method, path, "1.1", 200), None)


def test_get_v1_loads_writes_no_access_line_and_every_other_record_passes():
    from flliper.srt.entrypoints import http_server as hs

    f = hs.LoadsAccessFilter()
    assert not f.filter(_rec("GET", "/v1/loads")) and not f.filter(_rec("GET", "/v1/loads?include=all"))
    assert f.filter(_rec("GET", "/v1/models")) and f.filter(_rec("POST", "/v1/loads")) and f.filter(_rec("GET", "/v1/loads/x"))
    assert f.filter(logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, "plain text", None, None))
    lg = logging.getLogger("uvicorn.access")
    n0 = sum(isinstance(x, hs.LoadsAccessFilter) for x in lg.filters)
    hs.quiet_loads_access_log()
    hs.quiet_loads_access_log()
    assert sum(isinstance(x, hs.LoadsAccessFilter) for x in lg.filters) == max(n0, 1)   # once


def _mut(fn, old, new, ns):
    src = textwrap.dedent(inspect.getsource(fn))
    assert src.count(old) == 1, old
    g = dict(ns)
    exec(src.replace(old, new), g)
    return g[fn.__name__]


def test_mutant_the_decode_progress_not_the_prompt_is_caught(monkeypatch):
    monkeypatch.setattr(li, "_req_load", _mut(li._req_load, "        done = prompt\n", "        done = 0\n", li.__dict__))
    with pytest.raises(AssertionError):
        test_two_snapshots_while_two_requests_decode_grow_and_the_prefill_shows_its_progress()


def test_mutant_the_cap_left_out_is_caught():
    m = _mut(li.SchedulerLoadInquirer._req_loads, "or ())[:cap]:", "or ()):", li.__dict__)
    reqs = [_req(f"r{i}", 10, 1, 0, 0) for i in range(12)]
    assert len(_inq(reqs, None, cap=8, fn=m)) == 12


def test_mutant_a_filter_on_every_path_is_caught(monkeypatch):
    from flliper.srt.entrypoints import http_server as hs

    m = _mut(hs.LoadsAccessFilter.filter, 'and str(a[2]).split("?", 1)[0] == "/v1/loads"', "", hs.__dict__)
    monkeypatch.setattr(hs.LoadsAccessFilter, "filter", m)
    with pytest.raises(AssertionError):
        test_get_v1_loads_writes_no_access_line_and_every_other_record_passes()
