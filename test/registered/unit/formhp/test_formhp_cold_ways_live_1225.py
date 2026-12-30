# SPDX-License-Identifier: Apache-2.0
"""Each way an expert in host RAM is computed can be taken out of a running server by itself, from the switch file, and put back: the 3080s' share of a wide pass, the experts left to the processor and
those fetched after all, the converted experts kept for the next time, the rows the cards read in place. A pass, once begun, goes one way to its end."""

import json

import numpy as np
import pytest
import torch

import test_formhp_pfhyb_1027 as H
import test_formhp_zc_plan_order_1225 as Z4
from flliper.srt import formhp_pf2b_switches as SW
from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_pfhyb as HY
from flliper.srt.layers.moe import formhp_zc as Z
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

T = 256
WAYS = ("STREAM_ALL_HOST_ONLY", "PFHYB", "PFHYB_CPU_MAX_ROWS", "PFHYB_RESCUE", "PFHYB_RESCUE_EARLY", "COLD_MCP_MIB", "ZC", "ZC_PEERS", "ZC_STAGE")


@pytest.fixture()
def switch(tmp_path, monkeypatch):
    """The file as a measurement writes it; ``switch()`` = everything back."""
    f = tmp_path / "switches.json"
    monkeypatch.setenv(SW.FILE_ENV, str(f))
    for w in WAYS:
        monkeypatch.delenv("FLLIPER_FORMHP_" + w, raising=False)
    SW.reset_for_tests()

    def write(**named):
        f.write_text(json.dumps({"FLLIPER_FORMHP_" + k: v for k, v in named.items()}))
        return SW.apply()

    yield write
    write()
    SW.reset_for_tests()


def test_the_file_reaches_every_one_of_them(switch):
    assert {"FLLIPER_FORMHP_" + w for w in WAYS} <= set(SW.NAMES)
    assert switch(**{w: "0" for w in WAYS}) == {"FLLIPER_FORMHP_" + w: "0" for w in WAYS}


# -- a wide pass ----------------------------------------------------------------------------------------------------------------------------
def a_pass(pc, seq, between=None):
    """Both layers of one pass -> per layer (the 5090's rows, the 3080s' rows, the rows left to the processor)."""
    out = []
    for l in range(H.L):
        pc.assign(l, seq + l, None, [H._E() for _ in range(H.R)], T, stream=True, n_cold=-1)
        s = pc.last[l]
        out.append((sorted(s[PC.CARD_HOST]), sorted(s[PC.CARD_P1] + s[PC.CARD_P2]), sorted(pc.dropped_of(l, T))))
        if between is not None and l == 0:
            between()
    return out


def all_rows(way):
    return all(sorted(a + b + c) == list(range(H.R)) for a, b, c in way)


def test_the_3080s_share_of_a_wide_pass_goes_and_comes_back(switch):
    pc = H._pc(H._hyb())
    before = a_pass(pc, 10)
    assert all(b for _a, b, _c in before) and all_rows(before)
    switch(STREAM_ALL_HOST_ONLY="1")
    off = a_pass(pc, 20)
    assert all(not b for _a, b, _c in off) and all_rows(off)
    assert (pc.share.owners[:, 1:] != PC.CARD_P1).all() and (pc.share.owners[:, 1:] != PC.CARD_P2).all(), "the board gives the 3080s nothing"
    switch()
    assert a_pass(pc, 30) == before


def test_no_expert_is_left_to_the_processor_while_the_hybrid_is_off(switch):
    pc = H._pc(H._hyb())
    before = a_pass(pc, 10)
    assert all(c for _a, _b, c in before)
    switch(PFHYB="0")
    off = a_pass(pc, 20)
    assert all(not c for _a, _b, c in off) and all_rows(off)
    switch()
    assert a_pass(pc, 30) == before


@pytest.mark.parametrize("name, value", [("STREAM_ALL_HOST_ONLY", "1"), ("PFHYB", "0")])
def test_a_pass_that_has_begun_goes_one_way_to_its_end(switch, name, value):
    """The owners of a layer are written while the layer before runs: a switch that moved in between would leave a row to two cards or to none."""
    pc = H._pc(H._hyb())
    before = a_pass(pc, 10)
    assert a_pass(pc, 20, between=lambda: switch(**{name: value})) == before
    assert a_pass(pc, 30) != before


def test_a_value_set_by_hand_stands_until_the_switch_moves(switch):
    pc = H._pc(H._hyb())
    pc.stream_all_host_only = True
    assert all(not b for _a, b, _c in a_pass(pc, 10))


def test_the_processors_width_and_the_fetching_are_asked_every_time(switch):
    assert HY.rescue_enabled()
    switch(PFHYB_RESCUE="0", PFHYB_CPU_MAX_ROWS="1")
    assert not HY.rescue_enabled()
    hyb = H._hyb()
    hyb.freeze(T, 0.106)
    assert hyb.select(0, list(range(H.R)), T)[1] == [], "a pass wider than the limit leaves nothing out"
    switch()
    assert HY.rescue_enabled()
    hyb.freeze(T, 0.106)
    assert hyb.select(0, list(range(H.R)), T)[1]


def test_the_converted_experts_go(switch):
    cs = CS.GpuStreamColdWave.__new__(CS.GpuStreamColdWave)
    cs.device = torch.device("cpu")
    assert cs._mcp_budget_mib(100.0) == 256
    switch(COLD_MCP_MIB="0")
    assert cs._mcp_budget_mib(100.5) == 256 and cs._mcp_budget_mib(101.5) == 0, "within a second"


# -- the rows the cards read in place -------------------------------------------------------------------------------------------------------
@pytest.fixture()
def zc(monkeypatch):
    r = Z4.Rig(monkeypatch)
    r.zc.stage, r.zc._stage_measured = True, True
    r.tick()
    return r


def owners(r):
    return set(r.zc.owner_h.ravel().tolist()), set(r.sh.zc_owner[r.zc._sel].ravel().tolist())


def one_round(r, rnd):
    slots = np.random.default_rng(rnd).integers(-1, Z4.ROWS, size=(Z4.LAYERS, 6, Z4.W.TOPK)).astype(np.int32)
    done = r.launch(rnd, slots)
    r.fwd.go()
    return all(np.array_equal(done[l], (slots[l] >= 0).astype(int)) for l in range(Z4.LAYERS))


def staged(r):
    return bool((r.zc.stage_par[:, Z.P_ON] > 0).all()), bool((r.zc.stage_par[:, Z.P_ON] > 0).any())


@pytest.mark.parametrize("name", ["ZC", "ZC_PEERS"])
def test_the_3080s_rows_go_to_the_door_at_the_next_tick(zc, switch, name):
    assert {Z.OWNER_PEER1, Z.OWNER_PEER2} <= owners(zc)[0] and one_round(zc, 5)
    switch(**{name: "0"})
    zc.tick(due=False)
    for t in owners(zc):
        assert not t & {Z.OWNER_PEER1, Z.OWNER_PEER2}, "the 5090's table and the board"
    assert name == "ZC_PEERS" or owners(zc)[0] == {Z.OWNER_CPU}
    assert one_round(zc, 6)
    zc.tick()
    assert not owners(zc)[0] & {Z.OWNER_PEER1, Z.OWNER_PEER2}, "and stay there, plan after plan"
    switch()
    zc.tick(due=False)
    assert {Z.OWNER_PEER1, Z.OWNER_PEER2} <= owners(zc)[0] and one_round(zc, 7)


@pytest.mark.parametrize("name, peers_stay", [("ZC", False), ("ZC_STAGE", True)])
def test_the_5090_takes_nothing_from_the_door_any_more(zc, switch, name, peers_stay):
    assert staged(zc) == (True, True)
    switch(**{name: "0"})
    zc.tick(due=False)
    assert staged(zc) == (False, False) and bool(owners(zc)[0] & {Z.OWNER_PEER1}) is peers_stay
    switch()
    zc.tick(due=False)
    assert staged(zc) == (True, True)


def test_a_tick_without_a_turned_switch_plans_only_when_it_is_due(zc, switch):
    zc.log.clear()
    zc.tick(due=False)
    assert zc.log == []
    switch(ZC="0")
    zc.tick(due=False)
    assert zc.log[-1] == "plan"
    zc.log.clear()
    zc.tick(due=False)
    assert zc.log == []
