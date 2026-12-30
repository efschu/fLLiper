# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-v100padshape-1201 (447): five cards above 270 336 tokens -- the V100 boot pools sized for ONE request of the full length.

Z1E75 (bcb365f770) 01.12., FLLIPER_FORMHP_PF2B_FIXED_REQS=1 + _FIXED_PREFIX=1048576: both V100 "STAGE PASS FAILED ... StageRefused:
graph capture for width 2048 nreq 2 at run time is FORBIDDEN" -- a padded block has its requests + one scratch segment. With 2 request slots
the card's ONE ask was its whole pool: "household refused 11977 MiB (room ceiling 10022 MiB)", the episode ran over three cards."""

import types

import pytest

from flliper.srt import formhp_pf2b_compute_1cat as C1
from flliper.srt import formhp_pf2b_gate as G


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(C1.PAD_SHAPE_ENV, raising=False)
    monkeypatch.delenv(G.NO_CUT_FALLBACK_ENV, raising=False)


def test_447_a_padded_block_needs_the_shape_of_one_request_more(monkeypatch):
    monkeypatch.setattr(C1, "lb_blocks_padded", lambda: True)
    assert C1.shape_requests(1) == 2            # the measured case: one request slot, the block = its rows + the scratch segment
    assert C1.shape_requests(4) == 5 and C1.shape_requests(0) == 2
    monkeypatch.setattr(C1, "lb_blocks_padded", lambda: False)
    assert C1.shape_requests(1) == 1            # the old form pads nothing: its tail width has a shape of its own
    monkeypatch.setattr(C1, "lb_blocks_padded", lambda: True)
    monkeypatch.setenv(C1.PAD_SHAPE_ENV, "0")
    assert C1.shape_requests(1) == 1            # the switch: the shapes of before


def test_447_the_figures_of_the_two_boots():
    assert 1 * (1048576 + 4 * 2048) == 1056768 and 4 * (262144 + 4 * 2048) == 1081344      # one request of the full length needs no more pages
    assert 11977 > 10022 and 8712 + (4450 - 4204) < 10022                                  # the whole pool of 2 slots does not fit the card's room, of 1 slot it does


def _stage(card, l0, l1):
    return types.SimpleNamespace(card=card, l0=l0, l1=l1, layers=l1 - l0)


def _S(plans, pinned=True):
    calls = []

    def plan(rows, prefix0, **kw):
        calls.append(kw)
        return plans[len(calls) - 1]

    return types.SimpleNamespace(V100_CARDS=frozenset({"v100a", "v100b"}), plan=plan, calls=calls,
                                 boot_ranges=lambda: ({"v100a": (37, 40), "v100b": (28, 29)} if pinned else {}),
                                 rates=lambda v100_free=None: {"v100_free": v100_free})


EP = types.SimpleNamespace(prefix0=0, v100_qsa=True, requests=1, rope_stage=3)
NO_CUT = types.SimpleNamespace(verdict="pf2a", reason="vram / rules: no cut fits (swap ceiling, the 5090 room, no-QSA cards, PLE layers)", stages=[])


def test_447_no_cut_with_the_v100_takes_the_plan_without_them(caplog):
    three = types.SimpleNamespace(verdict="stages", reason="gain -2.0 %", stages=[_stage("5090", 0, 32), _stage("3080a", 32, 40), _stage("3080b", 40, 48)])
    S = _S([three])
    with caplog.at_level("INFO"):
        got = G._without_v100_when_no_cut(NO_CUT, EP, [2048] * 4, S, {}, {}, 530000)
    assert got is three and len(S.calls) == 1
    assert S.calls[0]["rs"] == {"v100_free": {"v100a": None, "v100b": None}} and S.calls[0]["rope_stage"] == 3 and S.calls[0]["requests"] == 1
    assert "no stage plan WITH the V100" in caplog.text and "5090[0,32)3080a[32,40)3080b[40,48)" in caplog.text


def test_447_a_plan_that_stages_and_a_pool_without_a_pinned_v100_are_left_alone():
    five = types.SimpleNamespace(verdict="stages", reason="gain +20 %", stages=[_stage("5090", 0, 28), _stage("v100b", 28, 29)])
    S = _S([])
    assert G._without_v100_when_no_cut(five, EP, [2048], S, {}, {}, 130000) is five and S.calls == []
    S2 = _S([], pinned=False)
    assert G._without_v100_when_no_cut(NO_CUT, EP, [2048], S2, {}, {}, 530000) is NO_CUT and S2.calls == []


def test_447_no_plan_without_the_v100_either_and_the_switch_keep_the_verdict(monkeypatch):
    S = _S([NO_CUT])
    assert G._without_v100_when_no_cut(NO_CUT, EP, [2048], S, {}, {}, 530000) is NO_CUT and len(S.calls) == 1
    still_v100 = types.SimpleNamespace(verdict="stages", reason="", stages=[_stage("v100a", 37, 40)])
    assert G._without_v100_when_no_cut(NO_CUT, EP, [2048], _S([still_v100]), {}, {}, 530000) is NO_CUT
    monkeypatch.setenv(G.NO_CUT_FALLBACK_ENV, "0")
    S3 = _S([])
    assert G._without_v100_when_no_cut(NO_CUT, EP, [2048], S3, {}, {}, 530000) is NO_CUT and S3.calls == []


def test_447_a_planner_that_raises_never_breaks_the_plan():
    def boom(rows, prefix0, **kw):
        raise RuntimeError("planner down")

    S = types.SimpleNamespace(V100_CARDS=frozenset({"v100a"}), plan=boom, boot_ranges=lambda: {"v100a": (37, 40)}, rates=lambda v100_free=None: {})
    assert G._without_v100_when_no_cut(NO_CUT, EP, [2048], S, {}, {}, 530000) is NO_CUT


def _device_offers(S):
    return {"3080a": S.Offer("3080a", 0.0, 17271.0, True, True, "household"), "3080b": S.Offer("3080b", 0.0, 17271.0, True, True, "household"),
            "v100a": S.Offer("v100a", 1821.0, 10022.0, True, True, "household"), "v100b": S.Offer("v100b", 2911.0, 10272.0, True, True, "household")}


def test_447c_a_v100s_lent_rows_are_not_charged_to_the_5090s_room(monkeypatch):
    """The offers of Z1E75 ("3080a=free0/ceil17271/lend1 ... v100a=free1821/ceil10022/lend1 v100b=free2911/ceil10272/lend1"), the
    pinned five-card cut at 523 697 + 8192 tokens."""
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_stages as S

    monkeypatch.delenv(S.V100_SWAP_ENV, raising=False)
    fam = list(EX._qsa_layers(48))
    old_dense, old_offers, old_stage = S.exec_releases_dense(), getattr(S._CTX, "offers", None), getattr(S._CTX, "rope_stage", None)
    try:
        S.set_exec_releases_dense(True)
        S._CTX.offers, S._CTX.rope_stage = _device_offers(S), 2
        rs = S.rates(v100_free={"v100a": (1821.0, "household", 0), "v100b": (2911.0, "household", 0)})
        five = [S.Stage(c, a, b, sum(1 for l in range(a, b) if fam[l])) for c, a, b in
                (("5090", 0, 28), ("v100b", 28, 29), ("3080a", 29, 37), ("v100a", 37, 40), ("3080b", 40, 48))]
        need, limit, swap, ok = S.vram(five, 2048, 531889, 1, fam, rs, 1, episode_tokens=531889)
        assert swap["v100a"] > 500.0                                        # v100a lends (its need is above its free MiB) ...
        assert abs(need["5090"] - (swap["3080a"] + swap["3080b"])) < 1.0    # ... and the 5090's room takes the 3080s' experts only
        assert ok and need["5090"] <= limit["5090"]
        monkeypatch.setenv(S.V100_SWAP_ENV, "0")                            # as before: 783 MiB too much, "no cut fits"
        need0, limit0, swap0, ok0 = S.vram(five, 2048, 531889, 1, fam, rs, 1, episode_tokens=531889)
        assert not ok0 and need0["5090"] > limit0["5090"] and abs(need0["5090"] - need["5090"] - swap0["v100a"]) < 1.0
        monkeypatch.delenv(S.V100_SWAP_ENV)
        assert S.host_takes_swap("3080a") and S.host_takes_swap("3080b") and not S.host_takes_swap("v100a") and not S.host_takes_swap("v100b")
    finally:
        S.set_exec_releases_dense(old_dense[0], old_dense[1])
        S._CTX.offers, S._CTX.rope_stage = old_offers, old_stage


def test_448_the_precheck_counts_the_yarn_limit_with_the_episodes_stage(monkeypatch):
    """Z1E76: 523 697 tokens at stage 2, "precheck-refused (V100 QSA planned but no longer allowed: v100a:yarn>262144)"."""
    from flliper.srt import formhp_pf2b_qsa as Q
    from flliper.srt import formhp_pf2b_stages as S

    asked = []

    def reasons(prefix_end, x, rope_stage=1):
        asked.append((int(prefix_end), int(rope_stage)))
        lim = 262144 * max(1, int(rope_stage))
        return {"v100a": f"yarn>{lim}"} if int(prefix_end) > lim else {}

    monkeypatch.setattr(Q, "_planner", lambda: types.SimpleNamespace(no_qsa_reasons=reasons))
    monkeypatch.setattr(Q, "v100_attn_layers", lambda plan: {"v100a": 1})
    plan = types.SimpleNamespace(prefix0=0, tokens=523697)
    assert Q.precheck(plan, prefix_end=523697, x=True) == "V100 QSA planned but no longer allowed: v100a:yarn>262144"     # without the stage: the old answer
    assert Q.precheck(plan, prefix_end=523697, x=True, rope_stage=2) is None
    assert Q.precheck(types.SimpleNamespace(prefix0=0, tokens=1008559), prefix_end=1008559, x=True, rope_stage=4) is None
    assert Q.precheck(types.SimpleNamespace(prefix0=0, tokens=530000), prefix_end=530000, x=True, rope_stage=2).endswith("v100a:yarn>524288")
    assert asked == [(523697, 1), (523697, 2), (1008559, 4), (530000, 2)]
    assert S is not None
