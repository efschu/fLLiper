"""formhp-pf2b-pendingfloor-1130 (429): an unforced PF2b episode begins only at 100 000 PENDING tokens.

Device Z1E56 (750f14fcb8):
"plan episode: verdict=stages reason=gain +31.4 % ... tokens=45851" -> 15.3 s; the same prompt on today's path 12.0-12.9 s.
"""
from __future__ import annotations

import pytest

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_pf2b_gate as G
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(G.MIN_PENDING_ENV, raising=False)
    G._PENDING_FLOOR.update(last=0, n=0)
    monkeypatch.setattr(G, "force_left", lambda: 0)
    yield
    G._PENDING_FLOOR.update(last=0, n=0)


def test_429_the_floor_is_100k_pending_tokens_and_the_depth_does_not_count():
    assert G.min_pending_tokens() == 100000
    assert G.below_pending_floor(45851)              # the device case: the planner said +31.4 %, the request was slower
    assert G.below_pending_floor(99999)
    assert not G.below_pending_floor(100000) and not G.below_pending_floor(126243)
    assert not G.below_pending_floor(262144 + 600)   # a session that crossed a YaRN stage: everything from 0 is pending


def test_429_one_line_per_request_the_falling_rest_is_silent(caplog):
    with caplog.at_level("INFO"):
        for rest in (60000, 44000, 28000, 12000):    # one request, pass after pass
            assert G.below_pending_floor(rest)
        assert G.below_pending_floor(70000)          # the next request
    lines = [r.getMessage() for r in caplog.records if "PENDING tokens" in r.getMessage()]
    assert len(lines) == 2 and "(60000 rows)" in lines[0] and "(70000 rows)" in lines[1] and G._PENDING_FLOOR["n"] == 5


def test_429_a_forced_test_episode_and_the_switch_keep_the_old_way(monkeypatch):
    monkeypatch.setattr(G, "force_left", lambda: 3)  # a test's force stands: its own minimum decides (FORCE_MIN_TOKENS)
    assert not G.below_pending_floor(45851)
    monkeypatch.setattr(G, "force_left", lambda: 0)
    monkeypatch.setenv(G.MIN_PENDING_ENV, "0")       # 0 = no floor
    assert G.min_pending_tokens() == 0 and not G.below_pending_floor(45851)
    monkeypatch.setenv(G.MIN_PENDING_ENV, "nonsense")
    assert G.min_pending_tokens() == G.MIN_PENDING_DEFAULT
    monkeypatch.setattr(G, "force_left", lambda: (_ for _ in ()).throw(RuntimeError("x")))
    monkeypatch.delenv(G.MIN_PENDING_ENV, raising=False)
    assert G.below_pending_floor(45851) is False     # never raises: the gate decides as before


def test_429_the_household_hook_begins_no_episode_below_the_floor(monkeypatch):
    begun = []
    monkeypatch.setattr(G, "episode_begin", lambda rest, *a, **k: begun.append(int(rest)) or object())
    monkeypatch.setattr(CF, "longrest_min_rows", lambda: 6144)
    CF.PF2B_HAUS_EP["ep"] = None
    try:
        CF._pf2b_haus_episode(45851, False)
        assert begun == [] and CF.PF2B_HAUS_EP["ep"] is None
        CF._pf2b_haus_episode(126243, False)
        assert begun == [126243] and CF.PF2B_HAUS_EP["ep"] is not None
    finally:
        CF.PF2B_HAUS_EP["ep"] = None


# ---- (430): at / above the floor the threshold decides, a price is named only ---------------------------------------------------------------------
import types  # noqa: E402


def _plan(verdict, reason, cards=(("5090", 28), ("3080a", 8), ("3080b", 8))):
    return types.SimpleNamespace(verdict=verdict, reason=reason, stages=[types.SimpleNamespace(card=c, layers=n) for c, n in cards])


def test_430_a_price_does_not_take_a_request_of_100k_pending_tokens_off_pf2b():
    """Device Z1E58: "verdict=pf2a reason=layer-bound, measured this boot ... tokens=125163" -> 30.6 s on today's path; forced 25.4 s."""
    G.PENDING_RULE_STATS.update(gain=0, measured=0)
    p = G._pending_rule(_plan("pf2a", "gain +4.2 % below 10 %"), 125163)
    assert p.verdict == "stages" and "the threshold decides" in p.reason and "gain +4.2 % below 10 %" in p.reason and G.PENDING_RULE_STATS["gain"] == 1
    # below the floor the planner's price decides as before (no episode begins there anyway: test_429)
    assert G._pending_rule(_plan("pf2a", "gain +4.2 % below 10 %"), 99999).verdict == "pf2a"
    # refusals that are no price stand, and a cut without a stage beside the 5090 is no stage episode
    assert G._pending_rule(_plan("pf2a", "vram / rules: no cut fits (swap ceiling, the 5090 room, no-QSA cards, PLE layers)"), 300000).verdict == "pf2a"
    assert G._pending_rule(_plan("pf2a", "the best cut keeps every layer on the 5090"), 300000).verdict == "pf2a"
    assert G._pending_rule(_plan("pf2a", "gain -2.6 % below 10 %", cards=(("5090", 48),)), 786432).verdict == "pf2a"
    assert G._pending_rule(_plan("pf2a", "gain -2.6 % below 10 %"), 786432 + 600).verdict == "stages"     # the YaRN stage 4 size: priced below 0, PF2b by the rule
    assert G._pending_rule(_plan("stages", "gain +40.6 %"), 125163).reason == "gain +40.6 %"


def test_430_the_measured_price_of_the_boot_is_named_only_at_the_floor(monkeypatch):
    from flliper.srt import formhp_pf2b_gain as gain
    from flliper.srt import formhp_pf2b_lbpool as lbp
    from flliper.srt import formhp_pf2b_lbprice as lbpr

    monkeypatch.setattr(lbp, "on", lambda: True)
    monkeypatch.setattr(gain, "today_rate_high", lambda rows: 4996.0)
    monkeypatch.setattr(lbpr, "plan_verdict", lambda rest, rate: {"verdict": "today", "text": "layer-bound, measured this boot: stage 26975 ms vs today 25054 ms"})
    G.PENDING_RULE_STATS.update(gain=0, measured=0)
    p = _plan("stages", "gain +40.6 %")
    assert G._lb_measured_verdict(p, [13440] * 9 + [4203]) == "stages"            # 125 163 pending tokens
    assert "the threshold decides" in p.reason and "measured this boot" in p.reason and G.PENDING_RULE_STATS["measured"] == 1
    q = _plan("stages", "gain +30.3 %")
    assert G._lb_measured_verdict(q, [13440] * 3 + [5531]) == "pf2a"              # 45 851: below the floor the measured price decides as before
    monkeypatch.setenv(G.MIN_PENDING_ENV, "0")                                    # no floor: as before everywhere
    r = _plan("stages", "gain +40.6 %")
    assert G._lb_measured_verdict(r, [13440] * 9 + [4203]) == "pf2a"
