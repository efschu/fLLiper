"""(364) formhp-boothold-1129: the foreign-request hold of FORMHP-CXXWARM stands BEFORE the server accepts its first request.

THE METAL (boot ..._0d54a32fd7_1129_140353.D.log, image Z1E11, chain g25zr38k). "Uvicorn running on http://0.0.0.0:30032",
"FORMHP-CXXWARM ON (scheduler-side recording ...)": the standalone route slept a second, polled /model_info and only then set the
hold. A "POST /v1/chat/completions" of 307 tokens from outside passed in that second -- "FORMHP-SEATS HOLD warmup released_at=foreign_rid
rid=2b05e2e5... held=2106 MiB held_for_s=5.0" (the boots before: held_for_s=142.6 / 150.8, after the verdict) --, the warm phases lost
their 8 held seats ("REC FAILED kind=timeout by=phase growbs-sampling-bs8: seats not granted after 183 s", "BOOT FAIL: 7 key(s) not
recorded") and the next 125k request hung for ten minutes.

THE RULE. ``boot_hold_begin`` (the lifespan, before the warm-up thread and before the first accept) makes ``warming()`` true; the boot's
own rids pass; ``boot_hold_end`` (the standalone route returned) ends it; the window between a failed recording and the HTTP fallback is
closed; the hold has its own deadline.

DANGER DIRECTIONS tested: the hold never stands where the HTTP warm-up's own (foreign) request must pass; a hold nobody ended ends itself
by name; ending is idempotent; the switch restores the old behaviour; the scheduler names a breach, decides nothing."""
from __future__ import annotations

import asyncio
import logging
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt import formhp_cxxwarm as cw  # noqa: E402
from flliper.srt import formhp_seats as fs  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

from test_formhp_cxxwarm_rec_1111 import ARGS as REC_ARGS, DONE_OK, Poster, _complete, _setup  # noqa: E402

D = types.SimpleNamespace(speculative_algorithm="DFLASH", skip_server_warmup=True)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_CXXWARM", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXWARM_BOOT_HOLD", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXREC_TOTAL_S", raising=False)

    def reset():
        cw._WARMING.clear()
        cw._BOOT_HOLD.clear()
        cw._BOOT_HOLD_T.update(t0=0.0, limit=0.0, expired=False)
        cw._HELD.update(n=0, said=False)

    reset()
    yield
    reset()


def _waits(rid, for_s=0.25):
    """True = the request is still held after ``for_s``."""

    async def go():
        try:
            await asyncio.wait_for(cw.hold_foreign(rid), timeout=for_s)
            return False
        except asyncio.TimeoutError:
            return True

    return asyncio.run(go())


def test_metal_the_hold_stands_before_a_warm_phase_was_posted(caplog):
    """The second of the metal: the port is open, no phase has been posted (``_WARMING`` clear). The old code let the request through."""
    assert cw.warming() is False, "the wall of the metal: nothing held a request before run_rec was entered"
    with caplog.at_level(logging.INFO):
        assert cw.boot_hold_begin(D) is True
    assert not cw._WARMING.is_set() and cw.warming() is True
    assert _waits("2b05e2e52235482a92dab737ebc3749a") is True
    assert any("BOOT-HOLD ON" in m for m in caplog.messages)
    assert cw._HELD["n"] == 1


def test_the_boots_own_requests_pass():
    """GO / WAIT / smoke / phase rids and health probes are never held: the route cannot block itself."""
    cw.boot_hold_begin(D)
    for rid in (cw.RID_PREFIX + "rec-go-1", cw.RID_PREFIX + "rec-wait-2", cw.RID_PREFIX + "smoke-3", cw._health_prefix() + "_x",
                [cw.RID_PREFIX + "growbs-1", cw.RID_PREFIX + "growbs-2"]):
        assert _waits(rid, 0.2) is False, rid
    assert _waits([cw.RID_PREFIX + "growbs-1", "a-user-rid"], 0.2) is True, "a batch with one foreign rid is foreign"


def test_the_end_releases_the_waiting_request(caplog):
    cw.boot_hold_begin(D)

    async def go():
        t = asyncio.ensure_future(cw.hold_foreign("user-1"))
        await asyncio.sleep(0.15)
        assert not t.done()
        assert cw.boot_hold_end("the standalone warm route returned") is True
        await asyncio.wait_for(t, timeout=1.0)

    with caplog.at_level(logging.INFO):
        asyncio.run(go())
    assert cw.warming() is False
    assert any("BOOT-HOLD released (the standalone warm route returned): 1 foreign request(s)" in m for m in caplog.messages)
    assert cw.boot_hold_end() is False, "idempotent: nothing stood any more"


def test_the_gap_behind_the_recording_stays_closed(monkeypatch):
    """run_rec's finally clears ``_WARMING`` before its smoke request (and before a fallback's ``run`` sets it again): with the boot's
    hold a foreign request still waits there. Seen from inside the real run_rec, at the smoke post."""
    _setup(monkeypatch)
    cw.boot_hold_begin(D)
    seen = {}

    class P(Poster):
        def __call__(self, js):
            if str(js["rid"]).startswith(cw.RID_PREFIX + "smoke-"):
                seen["warming_flag"] = cw._WARMING.is_set()
                seen["warming"] = cw.warming()
            return super().__call__(js)

    assert cw.run_rec(REC_ARGS, P(), lambda: _complete(), lambda: dict(DONE_OK), vocab=32000) is True
    assert seen == {"warming_flag": False, "warming": True}, seen
    assert cw.warming() is True, "only the route's return ends the boot's hold"
    cw.boot_hold_end()
    assert cw.warming() is False


@pytest.mark.parametrize("args,env", [
    (types.SimpleNamespace(speculative_algorithm="DFLASH", skip_server_warmup=False), {}),      # the HTTP warm-up's request must pass
    (types.SimpleNamespace(speculative_algorithm="", skip_server_warmup=True), {}),             # no DFlash: no warm phases
    (D, {"FLLIPER_FORMHP_CXXWARM": "0"}),                                                       # CXXWARM off
    (D, {"FLLIPER_FORMHP": "0"}),                                                               # not Form B
    (D, {"FLLIPER_FORMHP_CXXWARM_BOOT_HOLD": "0"}),                                             # the switch: the old behaviour
])
def test_no_hold_where_no_standalone_warm_route_runs(monkeypatch, args, env):
    """DEADLOCK DIRECTION: where nobody will call ``boot_hold_end`` -- or where the boot's own request is a foreign rid -- nothing stands."""
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert cw.boot_hold_begin(args) is False
    assert cw.warming() is False and _waits("user-1", 0.1) is False


def test_a_hold_nobody_ended_ends_itself_by_name(monkeypatch, caplog):
    """The warm-up thread never returned: the hold's own deadline (recording limit + slack) lets the requests through, once, as an error."""
    monkeypatch.setenv("FLLIPER_FORMHP_CXXREC_TOTAL_S", "60")
    now = [1000.0]
    assert cw.boot_hold_begin(D, clock=lambda: now[0]) is True
    lim = cw.boot_hold_limit_s()
    assert lim == 60.0 + cw.BOOT_HOLD_SLACK_S
    now[0] += lim - 1.0
    assert cw._boot_hold_standing(clock=lambda: now[0]) is True
    now[0] += 2.0
    with caplog.at_level(logging.ERROR):
        assert cw._boot_hold_standing(clock=lambda: now[0]) is False
        assert cw._boot_hold_standing(clock=lambda: now[0]) is False
    assert [m for m in caplog.messages if "BOOT-HOLD EXPIRED" in m].__len__() == 1
    assert not cw._BOOT_HOLD.is_set() and cw.warming() is False


def test_the_running_warm_phases_still_hold_without_the_boot_hold():
    """Unchanged: ``_WARMING`` alone holds (the HTTP-warm-up route, where the boot's hold never stands)."""
    cw._WARMING.set()
    assert cw.warming() is True and _waits("user-1", 0.1) is True
    cw._WARMING.clear()
    assert _waits("user-1", 0.1) is False


def test_wiring_the_lifespan_sets_it_before_the_thread_and_the_route_ends_it():
    """The order is the fix: ``boot_hold_begin`` textually before ``warmup_thread.start()`` (which is before the lifespan's yield = the
    first accept); ``boot_hold_end`` in a finally around the standalone route."""
    import os

    here = os.path.dirname(os.path.abspath(cw.__file__))
    src = open(os.path.join(here, "entrypoints", "http_server.py"), encoding="utf-8").read()
    i_begin = src.index("_cw_boot.boot_hold_begin(server_args)")
    i_thread = src.index("warmup_thread.start()")
    assert i_begin < i_thread < src.index("# Start the HTTP server", i_thread)
    i_try = src.index("_cxx_ok = _formhp_cxxwarm_standalone(server_args)")
    i_fin = src.index("finally:", i_try)
    i_end = src.index("_cw_boot.boot_hold_end(", i_fin)
    assert i_try < i_fin < i_end < src.index("if not _cxx_ok:", i_end)
    assert src.count("_formhp_cxxwarm_standalone(server_args)") == 1, "the one call of the route is the guarded one"


class _Rec:
    def __init__(self, st):
        self.st = st

    def status(self):
        return dict(self.st)


def test_the_scheduler_names_a_breach_and_decides_nothing(monkeypatch, caplog):
    """A foreign rid while the recording runs: one error line with the phase. After the recording (done) or before a GO: silence."""
    from flliper.srt import formhp_cxxrec as cr

    monkeypatch.setattr(cr, "status", _Rec({"state": "run", "done": False, "go": True, "phase": "growbs-sampling-bs8", "phase_idx": 9,
                                            "phases": 16}).status)
    with caplog.at_level(logging.ERROR):
        assert fs._note_hold_breach("2b05e2e52235482a92dab737ebc3749a") is True
    assert any("HOLD warmup BREACH: foreign rid 2b05e2e5" in m and "phase=growbs-sampling-bs8 9/16" in m for m in caplog.messages)
    monkeypatch.setattr(cr, "status", _Rec({"state": "done", "done": True, "go": True}).status)
    assert fs._note_hold_breach("user-1") is False
    monkeypatch.setattr(cr, "status", _Rec({"state": "idle", "done": False, "go": False}).status)
    assert fs._note_hold_breach("user-1") is False
    monkeypatch.setattr(cr, "status", lambda: (_ for _ in ()).throw(RuntimeError("unreadable")))
    assert fs._note_hold_breach("user-1") is False, "a name, never a raise in the intake"


def test_note_request_in_calls_the_breach_name_once(monkeypatch):
    """The intake's first foreign rid passes through the name; warm rids and later rids do not."""
    calls = []
    monkeypatch.setattr(fs, "_note_hold_breach", lambda rid: calls.append(rid) or True)
    monkeypatch.setitem(fs._WARM, "over", False)
    monkeypatch.setitem(fs._WARM, "pending", False)
    monkeypatch.setattr(fs, "_RT", None)
    fs.note_request_in(fs._WARM_RID_PREFIX + "rec-go-1")
    fs.note_request_in("HEALTH_CHECK_1")
    assert calls == []
    fs.note_request_in("user-1")
    fs.note_request_in("user-2")
    assert calls == ["user-1"]
