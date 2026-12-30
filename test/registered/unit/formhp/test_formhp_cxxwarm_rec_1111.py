"""cxx-rec-1111: the scheduler-side recording path of FORMHP-CXXWARM (formhp_cxxrec) beside the HTTP phase runner.

Pinned here (CPU):
  * run_rec: ONE GO request first (rid formhp-cxxwarm-rec-go-), then ONE WAIT request (rid formhp-cxxwarm-rec-wait-) that the scheduler
    parks until the recording is over -- no poll, no sleep seam any more --, then ONE read of get_rec_status(), the verdict through the
    shared helper verdict_and_log and ONE smoke request (rid formhp-cxxwarm-smoke-, max_new_tokens 16) only on a green verdict;
  * the WAIT travels through ``post_wait`` (the HTTP side's uncapped post) with the whole recording's limit as its timeout;
  * a failure that more rounds can heal (a scheduler-side fail_kind, a WAIT that timed out / failed, a recorder that never armed, a
    status that is missing or not done) falls back to the HTTP phases (ABORT steering rid first where the machine may still run)
    unless the fail_kind is dead_key or FLLIPER_FORMHP_CXXREC_FALLBACK=0 -- then it stays the named BOOT FAIL (strict default: False),
  * the hold: warming() is True while the recorder is waited for, False after the return;
  * rec_enabled(): FLLIPER_FORMHP_CXXREC default on;
  * the wiring in http_server._formhp_cxxwarm: rec_enabled() picks run_rec with _rec_status and _post_wait, the old _cw.run line stays.
"""

from __future__ import annotations

import inspect
import logging
import os
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt import formhp_cxxwarm as cw  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

ARGS = types.SimpleNamespace(max_running_requests=2, speculative_draft_window_size=2048, speculative_num_draft_tokens=8,
                             chunked_prefill_size=16384)

DONE_OK = {"state": "done", "done": True, "ok": True}


class ReadTimeout(Exception):
    """Named like requests' timeout errors: run_rec classifies a WAIT failure by 'timeout' in the type name."""


def _complete(max_bs=2):
    """A status the shared verdict accepts for bs 1..max_bs -- masked form (FLLIPER_FORMHP_AK_MASKED_FORM default 1): both tail key
    families carry "/narrow", the sampling family additionally "/sampling=". """
    tail = {}
    prep = {}
    for bs in range(1, max_bs + 1):
        tail[f"bs{bs}/track=True/interval=256/narrow"] = "armed"
        tail[f"bs{bs}/track=True/interval=256/narrow/sampling=selacc"] = "armed"
        prep[f"bs{bs}/block8/g{bs}"] = "pass"
    return {"tail": tail, "prep": prep, "chain": "armed", "tail_bs_armed": list(range(1, max_bs + 1)),
            "prep_bs_pass": list(range(1, max_bs + 1)), "run_rounds": 1}


class Poster:
    """post / post_wait fake: records every body, can raise for the WAIT, the ABORT or a prefix of rids (a bs>1 phase carries a LIST of rids)."""

    def __init__(self, wait_exc=None, abort_exc=None, fail_prefix=None):
        self.sent = []
        self.wait_exc = wait_exc
        self.abort_exc = abort_exc
        self.fail_prefix = fail_prefix

    def __call__(self, js):
        rid = str(js["rid"])
        self.sent.append(js)
        if rid.startswith("formhp-cxxwarm-rec-wait-") and self.wait_exc is not None:
            raise self.wait_exc
        if rid.startswith("formhp-cxxwarm-rec-abort-") and self.abort_exc is not None:
            raise self.abort_exc
        if self.fail_prefix and rid.startswith(self.fail_prefix):
            raise RuntimeError("intake down")

    @property
    def rids(self):
        return [str(s["rid"]) for s in self.sent]


def _http_phase_rid(r):
    return r.startswith("formhp-cxxwarm-grow") or r.startswith("formhp-cxxwarm-prewarm")


def _setup(monkeypatch, strict=True):
    if strict:
        monkeypatch.delenv("FLLIPER_FORMHP_CXXWARM_STRICT", raising=False)
    else:
        monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_STRICT", "0")
    monkeypatch.delenv("FLLIPER_FORMHP_AK_MASKED_FORM", raising=False)  # masked form is the default: keys carry "/narrow"
    monkeypatch.delenv("FLLIPER_FORMHP_CXXREC_FALLBACK", raising=False)


def test_rec_happy_path(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _setup(monkeypatch)
    post = Poster()
    ok = cw.run_rec(ARGS, post, lambda: _complete(), lambda: dict(DONE_OK), vocab=32000)
    assert ok is True
    rids = post.rids
    assert len(rids) == 3, rids
    assert "formhp-cxxwarm-rec-go-" in rids[0]                              # the GO request came FIRST
    assert post.sent[0]["sampling_params"]["max_new_tokens"] == 1
    assert "formhp-cxxwarm-rec-wait-" in rids[1]                            # then the WAIT that ends with the recording
    assert "formhp-cxxwarm-smoke-" in rids[2]                               # then the coherence smoke
    assert post.sent[2]["sampling_params"]["max_new_tokens"] == 16
    assert any("BOOT OK keys" in m for m in caplog.messages)
    assert any("SMOKE OK" in m for m in caplog.messages)


def test_rec_failed_scheduler_side(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _setup(monkeypatch)
    # fail_kind dead_key: no fallback (more requests cannot heal a dead key) -- the named BOOT FAIL stays
    st = {"state": "failed", "done": True, "ok": False, "fail": "dead key tail:bs2/x", "fail_kind": "dead_key"}
    post = Poster()
    assert cw.run_rec(ARGS, post, lambda: _complete(), lambda: dict(st), vocab=32000) is False
    assert any("BOOT FAIL key=cxxrec by=dead key tail:bs2/x" in m for m in caplog.messages)
    assert len(post.sent) == 2 and "rec-go-" in post.rids[0] and "rec-wait-" in post.rids[1]    # strict fail: no smoke
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_STRICT", "0")
    post2 = Poster()
    assert cw.run_rec(ARGS, post2, lambda: _complete(), lambda: dict(st), vocab=32000) is True
    assert len(post2.sent) == 2                                             # not strict: still no smoke after a scheduler-side FAIL


def test_rec_verdict_miss_is_boot_fail(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _setup(monkeypatch)
    bad = _complete()
    bad["prep"]["bs1/block8/g1"] = "dead"                                   # a dead prep key: the verdict names it
    post = Poster()
    assert cw.run_rec(ARGS, post, lambda: bad, lambda: dict(DONE_OK), vocab=32000) is False
    assert any("BOOT FAIL key=prep:" in m for m in caplog.messages)
    assert len(post.sent) == 2                                              # verdict miss: no smoke


def test_wait_goes_through_post_wait_with_the_total_limit(monkeypatch):
    _setup(monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXREC_TOTAL_S", "120")
    post = Poster()
    seen = {}

    def post_wait(js, timeout=None):
        seen["rid"] = str(js["rid"])
        seen["timeout"] = timeout

    assert cw.run_rec(ARGS, post, lambda: _complete(), lambda: dict(DONE_OK), vocab=32000, post_wait=post_wait) is True
    assert seen["rid"].startswith("formhp-cxxwarm-rec-wait-") and seen["timeout"] == 120.0   # the whole recording's limit, no warm-up cap
    assert not any(r.startswith("formhp-cxxwarm-rec-wait-") for r in post.rids)            # and ONLY there


def test_no_poll_left():
    params = inspect.signature(cw.run_rec).parameters
    assert "poll_s" not in params and "sleep" not in params and "post_wait" in params
    assert not hasattr(cw, "REC_POLL_S")                                    # event (the WAIT answer), not a one-second status poll
    assert "sleep" not in inspect.getsource(cw.run_rec)


# ---- the HTTP fallback of a healable scheduler-side failure -------------------------------------------------------

@pytest.mark.parametrize("kind", ["seats", "feed", "timeout", "error", "abort", ""])
def test_rec_fail_kinds_fall_back(monkeypatch, caplog, kind):
    caplog.set_level(logging.INFO)
    _setup(monkeypatch)
    st = {"state": "failed", "done": True, "ok": False, "fail": f"phase greedy-bs2: {kind or 'no kind'}"}
    if kind:
        st["fail_kind"] = kind
    post = Poster()
    assert cw.run_rec(ARGS, post, lambda: _complete(), lambda: dict(st), vocab=32000) is True
    assert any(f"REC FAILED kind={kind or '-'} by=" in m and "falling back to the HTTP phases" in m for m in caplog.messages)
    rids = post.rids
    assert "formhp-cxxwarm-rec-go-" in rids[0] and "formhp-cxxwarm-rec-wait-" in rids[1]
    assert any(_http_phase_rid(r) for r in rids)                            # the HTTP phases ran
    assert "formhp-cxxwarm-smoke-" in rids[-1]                              # and the smoke probe follows the green fallback verdict


def test_rec_dead_key_no_fallback(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _setup(monkeypatch)
    st = {"state": "failed", "done": True, "ok": False, "fail": "dead key tail:bs2/x", "fail_kind": "dead_key"}
    post = Poster()
    assert cw.run_rec(ARGS, post, lambda: _complete(), lambda: dict(st), vocab=32000) is False
    assert any("BOOT FAIL key=cxxrec" in m for m in caplog.messages)
    assert len(post.sent) == 2  # ONLY GO and WAIT went out: a dead key never gets the HTTP phases
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_STRICT", "0")
    post2 = Poster()
    assert cw.run_rec(ARGS, post2, lambda: _complete(), lambda: dict(st), vocab=32000) is True
    assert len(post2.sent) == 2


def test_rec_fallback_switch_off(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _setup(monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXREC_FALLBACK", "0")
    st = {"state": "failed", "done": True, "ok": False, "fail": "phase prewarm: seats refused", "fail_kind": "seats"}
    post = Poster()
    assert cw.run_rec(ARGS, post, lambda: _complete(), lambda: dict(st), vocab=32000) is False
    assert len(post.sent) == 2 and "formhp-cxxwarm-rec-go-" in post.rids[0]
    assert any("BOOT FAIL key=cxxrec" in m for m in caplog.messages)
    assert not any("falling back to the HTTP phases" in m for m in caplog.messages)


def test_rec_wait_timeout_aborts_then_falls_back(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _setup(monkeypatch)
    post = Poster(wait_exc=ReadTimeout("read timed out"))
    assert cw.run_rec(ARGS, post, lambda: _complete(), lambda: dict(DONE_OK), vocab=32000) is True
    assert any("BOOT FAIL key=cxxrec by=timeout" in m for m in caplog.messages)
    assert any("REC FAILED kind=timeout by=" in m and "falling back to the HTTP phases" in m for m in caplog.messages)
    rids = post.rids
    i_go = next(i for i, r in enumerate(rids) if "rec-go-" in r)
    i_wt = next(i for i, r in enumerate(rids) if "rec-wait-" in r)
    i_ab = next(i for i, r in enumerate(rids) if r.startswith("formhp-cxxwarm-rec-abort-"))  # the machine is stopped FIRST
    i_ph = next(i for i, r in enumerate(rids) if _http_phase_rid(r))
    assert i_go < i_wt < i_ab < i_ph and "formhp-cxxwarm-smoke-" in rids[-1]
    # fallback off: the named BOOT FAIL stays, and the abort still went out
    monkeypatch.setenv("FLLIPER_FORMHP_CXXREC_FALLBACK", "0")
    post2 = Poster(wait_exc=ReadTimeout("read timed out"))
    assert cw.run_rec(ARGS, post2, lambda: _complete(), lambda: dict(DONE_OK), vocab=32000) is False
    assert any(r.startswith("formhp-cxxwarm-rec-abort-") for r in post2.rids) and not any(_http_phase_rid(r) for r in post2.rids)


def test_rec_wait_other_error_is_kind_error(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _setup(monkeypatch)
    post = Poster(wait_exc=RuntimeError("connection reset"))
    assert cw.run_rec(ARGS, post, lambda: _complete(), lambda: dict(DONE_OK), vocab=32000) is True
    assert any("REC FAILED kind=error by=RuntimeError" in m for m in caplog.messages)
    assert any(r.startswith("formhp-cxxwarm-rec-abort-") for r in post.rids)


def test_rec_never_armed_falls_back_at_once(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _setup(monkeypatch)
    # the GO was ignored by the scheduler (switch off there / no DFlash worker): the WAIT returned at once, the status says idle / no GO
    st = {"state": "idle", "done": False, "ok": False, "go": False}
    post = Poster()
    assert cw.run_rec(ARGS, post, lambda: _complete(), lambda: dict(st), vocab=32000) is True
    assert any("REC FAILED kind=no_arm" in m and "never armed" in m for m in caplog.messages)
    rids = post.rids
    assert any(_http_phase_rid(r) for r in rids)                            # not 3600 s of waiting: the HTTP phases follow directly
    assert not any(r.startswith("formhp-cxxwarm-rec-abort-") for r in rids)  # nothing runs on the scheduler side, nothing to abort
    monkeypatch.setenv("FLLIPER_FORMHP_CXXREC_FALLBACK", "0")
    post2 = Poster()
    assert cw.run_rec(ARGS, post2, lambda: _complete(), lambda: dict(st), vocab=32000) is False
    assert not any(_http_phase_rid(r) for r in post2.rids)


def test_rec_wait_answered_while_running_aborts_and_falls_back(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _setup(monkeypatch)
    st = {"state": "run", "done": False, "ok": False, "go": True}
    post = Poster()
    assert cw.run_rec(ARGS, post, lambda: _complete(), lambda: dict(st), vocab=32000) is True
    assert any("REC FAILED kind=not_done" in m for m in caplog.messages)
    rids = post.rids
    i_ab = next(i for i, r in enumerate(rids) if r.startswith("formhp-cxxwarm-rec-abort-"))
    i_ph = next(i for i, r in enumerate(rids) if _http_phase_rid(r))
    assert i_ab < i_ph


def test_rec_status_missing_after_wait_falls_back(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _setup(monkeypatch)
    post = Poster()

    def boom():
        raise RuntimeError("get_server_info down")

    assert cw.run_rec(ARGS, post, lambda: _complete(), boom, vocab=32000) is True
    assert any("REC FAILED kind=status" in m for m in caplog.messages)
    rids = post.rids
    i_ab = next(i for i, r in enumerate(rids) if r.startswith("formhp-cxxwarm-rec-abort-"))  # belt: an idempotent ABORT, the machine's state is unknown
    i_ph = next(i for i, r in enumerate(rids) if _http_phase_rid(r))
    assert i_ab < i_ph


def test_abort_post_failure_is_swallowed(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _setup(monkeypatch)
    post = Poster(wait_exc=ReadTimeout("read timed out"), abort_exc=RuntimeError("connection reset"))  # the steering is best effort
    assert cw.run_rec(ARGS, post, lambda: _complete(), lambda: dict(DONE_OK), vocab=32000) is True
    assert any("abort request missed" in m for m in caplog.messages)
    assert any(_http_phase_rid(r) for r in post.rids)
    assert post.rids[-1].startswith("formhp-cxxwarm-smoke-")                # the fallback ran to the end despite the missed ABORT


def test_fallback_keeps_strict_failure(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _setup(monkeypatch)
    st = {"state": "failed", "done": True, "ok": False, "fail": "phase greedy-bs1: seats refused", "fail_kind": "seats"}
    post = Poster(fail_prefix="formhp-cxxwarm-prewarm")                     # the fallback's own phases hit the same wall
    assert cw.run_rec(ARGS, post, lambda: _complete(), lambda: dict(st), vocab=32000) is False
    assert any("REC FAILED kind=seats" in m for m in caplog.messages)
    assert any("BOOT FAIL phase=" in m for m in caplog.messages)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_STRICT", "0")
    post2 = Poster(fail_prefix="formhp-cxxwarm-prewarm")
    assert cw.run_rec(ARGS, post2, lambda: _complete(), lambda: dict(st), vocab=32000) is True
    assert post2.rids[-1].startswith("formhp-cxxwarm-smoke-")


def test_rec_warming_flag():
    seen = []

    def rec():
        seen.append(cw.warming())
        return dict(DONE_OK)

    assert cw.run_rec(ARGS, Poster(), lambda: _complete(), rec) is True
    assert seen and all(seen) is True                                       # the status was read inside the hold
    assert cw.warming() is False                                            # the hold is over after the return


def test_go_post_failure(caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXWARM_STRICT", raising=False)

    def post(js):
        raise RuntimeError("connection refused")

    assert cw.run_rec(ARGS, post, lambda: _complete(), lambda: dict(DONE_OK)) is False
    assert any("BOOT FAIL phase=go by=RuntimeError" in m for m in caplog.messages)


def test_http_server_wiring():
    src_path = os.path.join(os.path.dirname(cw.__file__), "entrypoints", "http_server.py")
    with open(src_path, encoding="utf-8") as f:
        src = f.read()
    start = src.index("def _formhp_cxxwarm(")
    seg = src[start:]
    nxt = seg.index("\ndef ", 1)
    seg = seg[:nxt]
    assert "_cw.rec_enabled()" in seg
    assert "_cw.run_rec(" in seg
    assert "_rec_status" in seg
    assert "post_wait=_post_wait" in seg and "def _post_wait(" in seg
    assert "bool(_cw.run(server_args, _post, _status, vocab=vocab))" in seg  # the fallback line stays


def test_rec_enabled_default_on_and_switch(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CXXREC", raising=False)
    assert cw.rec_enabled() is True
    monkeypatch.setenv("FLLIPER_FORMHP_CXXREC", "0")
    assert cw.rec_enabled() is False


def test_run_still_logs_boot_ok_via_helper():
    src_run = inspect.getsource(cw._run)
    assert "verdict_and_log(" in src_run
    assert "BOOT OK keys" not in src_run                                    # the verdict conclusion moved into the helper
    assert "BOOT OK keys" in inspect.getsource(cw.verdict_and_log)
