"""(379) formhp-cxxrec-catchup-1129: a key that is warm again when the recorder is done gets its rounds before the verdict (CPU).

THE METAL (boot ..._ca2ed345aa_1129_232052.D.log, image Z1E22). The scheduler-side recorder ran every phase without a
failure. " FORMHP-CXXLOOP SELFTEST PASS stage=tail key=bs1/track=True/interval=256/narrow"; " FORMHP-CXXLOOP REARM stage=tail
key=bs1/track=True/interval=256/narrow: the recording is stale -- moved since it was made: fused_kv_helper._proj_workspace, ...,
realloc_generation -> the key records again"; in the same second "FORMHP-CXXWARM BOOT FAIL key=tail:bs1/track=True/interval=256/narrow
by=warm (last=fingerprint seen=0 tests=1 defers=0 waits=0)", "BOOT FAIL: 1 key(s) not recorded / self-tested at boot"; one second later
"SELFTEST PASS stage=tail key=bs1/track=True/interval=256/narrow" again. The HTTP route catches warm keys up before its verdict (section
14d); the recording path read the status once.

Pinned: the wall (switch off: the verdict fails on the warm key although nothing is dead); with the catch-up the key's phases are posted
again inside the hold and the verdict is green; a key that never arms ends after CATCHUP_ATTEMPTS and stays a named BOOT FAIL; a phase that
does not come back is a named BOOT FAIL; nothing is posted when no key is warm; a failed recording still takes the fallback, not this."""
from __future__ import annotations

import logging

import pytest

torch = pytest.importorskip("torch")

from flliper.srt import formhp_cxxwarm as cw  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

from test_formhp_cxxwarm_rec_1111 import ARGS, DONE_OK, Poster, _complete, _setup  # noqa: E402

KEY = "bs1/track=True/interval=256/narrow"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(cw.REC_CATCHUP_ENV, raising=False)
    cw._WARMING.clear()
    yield
    cw._WARMING.clear()


class World:
    """The scheduler's status: ``KEY`` is warm (re-armed behind the recorder) until ``heal_after`` catch-up phases of bs 1 were posted."""

    def __init__(self, post, heal_after=1):
        self.post, self.heal_after = post, heal_after

    def bs1_phases(self):
        return [r for r in self.post.rids if r.startswith(cw.RID_PREFIX) and "rec-" not in r and "smoke-" not in r]

    def status(self):
        st = _complete()
        if self.heal_after is None or len(self.bs1_phases()) < self.heal_after:
            st["tail"][KEY] = "warm"
        return st


def test_metal_without_the_catch_up_a_key_warm_at_the_verdict_fails_the_boot(monkeypatch, caplog):
    """The wall: the recording is done and ok, nothing is dead, one key re-armed -- BOOT FAIL."""
    _setup(monkeypatch)
    monkeypatch.setenv(cw.REC_CATCHUP_ENV, "0")
    post = Poster()
    w = World(post)
    with caplog.at_level(logging.INFO):
        assert cw.run_rec(ARGS, post, w.status, lambda: dict(DONE_OK), vocab=32000) is False
    assert f"BOOT FAIL key=tail:{KEY} by=warm" in caplog.text
    assert w.bs1_phases() == [] and not any("smoke-" in r for r in post.rids)


def test_the_warm_key_gets_its_phases_again_and_the_verdict_is_green(monkeypatch, caplog):
    _setup(monkeypatch)
    post = Poster()
    w = World(post, heal_after=1)
    seen_hold = []
    real = post.__call__

    with caplog.at_level(logging.INFO):
        ok = cw.run_rec(ARGS, lambda js: (seen_hold.append(cw.warming()), post(js))[1], w.status, lambda: dict(DONE_OK), vocab=32000)
    assert ok is True
    assert "REC done, but 1 key(s) are warm again (tail:" + KEY in caplog.text
    assert "REC-CATCHUP attempt=1/" in caplog.text and "BOOT OK" in caplog.text and "BOOT FAIL" not in caplog.text
    ph = w.bs1_phases()
    assert ph, "no catch-up phase was posted"
    assert all(cw.RID_PREFIX in r for r in ph), "the catch-up's requests must be the boot's own (they pass the hold)"
    i_first = post.rids.index(ph[0])
    assert all(seen_hold[: i_first + 1]), "the catch-up ran outside the hold"
    assert post.rids[-1].startswith(cw.RID_PREFIX + "smoke-"), "the smoke comes after the green verdict"


def test_a_key_that_never_arms_ends_after_the_attempts_and_stays_a_named_fail(monkeypatch, caplog):
    _setup(monkeypatch)
    post = Poster()
    w = World(post, heal_after=None)
    with caplog.at_level(logging.INFO):
        assert cw.run_rec(ARGS, post, w.status, lambda: dict(DONE_OK), vocab=32000) is False
    assert caplog.text.count("REC-CATCHUP attempt=") == cw.CATCHUP_ATTEMPTS
    assert f"BOOT FAIL key=tail:{KEY} by=warm" in caplog.text
    assert not any("smoke-" in r for r in post.rids)


def test_a_catch_up_phase_that_does_not_come_back_is_a_named_boot_fail(monkeypatch, caplog):
    _setup(monkeypatch)
    post = Poster()
    w = World(post, heal_after=1)

    def failing(js):
        rid = str(js["rid"])
        if rid.startswith(cw.RID_PREFIX) and "rec-" not in rid:
            raise RuntimeError("intake down")
        return post(js)

    with caplog.at_level(logging.INFO):
        assert cw.run_rec(ARGS, failing, w.status, lambda: dict(DONE_OK), vocab=32000) is False
    assert "BOOT FAIL phase=" in caplog.text and "(rec catch-up" in caplog.text
    assert cw.warming() is False, "the hold must be over after the return"


def test_nothing_is_posted_when_no_key_is_warm(monkeypatch):
    _setup(monkeypatch)
    post = Poster()
    assert cw.rec_catchup(ARGS, post, lambda: _complete(), 32000, 2) is True
    assert post.sent == []
    assert cw.run_rec(ARGS, post, lambda: _complete(), lambda: dict(DONE_OK), vocab=32000) is True
    assert [r.split("-")[2] for r in post.rids if "rec-" in r] == ["rec", "rec"] and len(post.sent) == 3   # GO, WAIT, smoke


def test_a_dead_key_is_not_caught_up(monkeypatch, caplog):
    """A dead key (its learning budget is spent) is the verdict's: no phase is posted for it."""
    _setup(monkeypatch)
    post = Poster()

    def status():
        st = _complete()
        st["tail"][KEY] = "dead:selftest"
        return st

    with caplog.at_level(logging.INFO):
        assert cw.rec_catchup(ARGS, post, status, 32000, 2) is True
    assert post.sent == [] and "REC done, but" not in caplog.text
