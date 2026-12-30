"""nemochonk-422b-1222: the measured excess over the plan is a fixed part of a wider pass, not a factor on its rows."""
from flliper.srt import formhp_chunk_fit as CF

M = CF.MIB
PLAN = lambda r: int((70 + 1.05 * r) * M)  # noqa: E731


def test_a_wider_pass_pays_the_excess_once():
    s = (1024, 3682 * M)
    assert CF.need_bytes(1024, s, PLAN) == s[1]
    assert CF.need_bytes(2048, s, PLAN) == PLAN(2048) + s[1] - PLAN(1024)
    assert CF.need_bytes(4096, s, PLAN) < int(PLAN(4096) * s[1] / PLAN(1024)) // 2


def test_narrower_and_cheaper_than_planned_stay_as_before(monkeypatch):
    s = (1024, 3682 * M)
    assert CF.need_bytes(512, s, PLAN) == int(PLAN(512) * s[1] / PLAN(1024))
    low = (1024, 500 * M)
    assert CF.need_bytes(4096, low, PLAN) == int(PLAN(4096) * low[1] / PLAN(1024))
    near = (1024, int(PLAN(1024) * 1.8))                                           # a plan that is about right: scaled, as before
    assert CF.need_bytes(4096, near, PLAN) == int(PLAN(4096) * near[1] / PLAN(1024))
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_NEED_FIXED_PART", "0")
    assert CF.need_bytes(4096, s, PLAN) == int(PLAN(4096) * s[1] / PLAN(1024))
