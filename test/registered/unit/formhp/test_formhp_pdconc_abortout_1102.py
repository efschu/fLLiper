# SPDX-License-Identifier: Apache-2.0
"""formhp-pdconc-abortout-1102: a refused side chunk's abort reaches the client. CPU only, plain pytest.

FAB0 (HEAD e8e668f19, boot_..._103618 line 5242): ``FORMHP-PDCONC abort output failed: AttributeError: 'Scheduler' object has no attribute
'stream_output'`` -- ``abort_reqs`` called ``sched.stream_output(...)``; the Scheduler streams through its OutputStreamer component
(``sched.output_streamer.stream_output``, as every abort path in scheduler.py does). The request was finished and its KV released, but the client of
the aborted read was never told.
"""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_pdconc as P


class _Req:
    def __init__(self, rid):
        self.rid = rid
        self.finished_reason = None
        self.to_finish = None

    def set_finish_with_abort(self, msg):
        self.to_finish = f"abort:{msg}"


def _sched(streamer):
    s = types.SimpleNamespace(chunked_req=None, tree_cache=object())  # NO ``stream_output`` attribute, like the real Scheduler
    if streamer is not None:
        s.output_streamer = streamer
    return s


def test_the_abort_is_streamed_through_the_output_streamer(monkeypatch, caplog):
    monkeypatch.setattr("flliper.srt.mem_cache.common.release_kv_cache", lambda req, tc, is_insert=False: None)
    seen = []
    streamer = types.SimpleNamespace(stream_output=lambda reqs, rl, skip_req=None: seen.append((list(reqs), rl)))
    r = _Req("rid-a")
    batch = types.SimpleNamespace(reqs=[r])
    with caplog.at_level(logging.ERROR):
        P.abort_reqs(_sched(streamer), batch, "side read OOM")
    assert seen == [([r], False)]  # RED on e8e668f19: AttributeError 'Scheduler' object has no attribute 'stream_output'
    assert r.finished_reason == "abort:side read OOM" and "abort output failed" not in caplog.text


def test_a_scheduler_without_a_streamer_is_named_not_raised(monkeypatch, caplog):
    monkeypatch.setattr("flliper.srt.mem_cache.common.release_kv_cache", lambda req, tc, is_insert=False: None)
    with caplog.at_level(logging.ERROR):
        P.abort_reqs(_sched(None), types.SimpleNamespace(reqs=[_Req("rid-b")]), "x")  # never raises into the scheduler loop
    assert "abort output failed" in caplog.text and "no output_streamer" in caplog.text
