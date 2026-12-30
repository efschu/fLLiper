# SPDX-License-Identifier: Apache-2.0
"""formhp-haus3080boot-1109: the 3080 VRAM households arm at boot WITHOUT a peer cold share.

Live boot ``boot_weg2_dkrnfnvfp4bbar1sw311091228_058c832b15_1109_122844.D.log``: "FORMHP-VRAMHAUS ARMED card=0/3/4" only, plus
"FORMHP-ZC peer seat 0 off: no shared board (the peer cold share did not open)". ``register_peers`` had one caller, ``HostPeerCold.__init__``
(via ``formhp_peer_vram.attach_host``); no cold share = no HostPeerCold = no call. Pinned: ``formhp_peer_vram.arm_households_at_boot`` arms cards 1/2
with no board at all, is idempotent with the board's attach, and the host construction calls it whether or not ``peer_share`` opened.
One file, plain pytest, never -n.
"""

from __future__ import annotations

import ast
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_peer_vram as pv  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMHAUS_PEER", raising=False)
    vh.reset_for_tests()
    pv.detach_host()
    b = lambda tot, res: types.SimpleNamespace(total_mib=tot, user_reserve_mib=res, floor_mib=res + 400)  # noqa: E731
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_vram_ledger",
                        types.SimpleNamespace(plan=lambda: types.SimpleNamespace(cards=[b(32607, 0), b(20480, 0), b(20480, 0)])))
    monkeypatch.setattr(vh._LOG, "keep_lines", 200)
    yield
    pv.detach_host()
    vh.reset_for_tests()


def test_no_cold_share_no_board_arms_both_3080s():
    assert pv.peer_cards() == []                                   # no HostPeerCold, no board: the live boot's state
    assert pv.arm_households_at_boot("host construction, no peer cold share") == (1, 2)
    assert set(vh._CARDS) == {1, 2} and set(vh._PEERS_AT_BOOT) == {1, 2}
    for c in (1, 2):
        s = vh._CARDS[c].snapshot
        assert s.total_mib == 20480 and s.hard_floor_mib == 400
    armed = [ln for ln in vh._LOG.lines if ln.startswith("FORMHP-VRAMHAUS ARMED card=1 ") or ln.startswith("FORMHP-VRAMHAUS ARMED card=2 ")]
    assert len(armed) == 2, vh._LOG.lines[-6:]
    assert any("PEER card=1 armed at boot (host construction, no peer cold share)" in ln for ln in vh._LOG.lines)
    assert any("PEER card=2 armed at boot" in ln for ln in vh._LOG.lines)
    assert vh._CARDS[1].snapshot.free_t < 0                         # no board: the free is read at the first ask / the peer's first round start


def test_idempotent_with_the_board_attach_later():
    def armed1():   # vh._LOG outlives reset_for_tests: count the lines THIS test adds
        return len([ln for ln in vh._LOG.lines if ln.startswith("FORMHP-VRAMHAUS ARMED card=1 ")])

    base = armed1()
    assert pv.arm_households_at_boot("host construction, no peer cold share") == (1, 2)
    assert armed1() == base + 1
    share = types.SimpleNamespace(stats=[[0.0] * 64 for _ in range(3)])
    pv.attach_host(share)                                           # the board attaches afterwards: nothing is armed twice
    assert pv.arm_households_at_boot("again") == ()
    assert armed1() == base + 1
    assert vh._PEERS_AT_BOOT[1] == "host construction, no peer cold share"


def test_switch_off_arms_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_PEER", "0")
    assert pv.arm_households_at_boot("x") == ()
    assert not vh._CARDS


def test_v100_cards_stay_with_their_mirror():
    vh.register_v100(3, lambda: (0, 0), total_mib=16144.0)
    vh.register_v100(4, lambda: (0, 0), total_mib=16144.0)
    assert vh.register_peers([1, 2, 3, 4], why="t") == (1, 2)


def test_construct_arms_regardless_of_peer_share():
    """The host construction calls ``arm_households_at_boot`` in the ``role == "host"`` branch that runs after (and independent of) the
    ``if peer_share is not None: attach_peer_cold`` block."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", "..", "..", "..", "python", "flliper", "srt", "formhp_construct.py"))
    tree = ast.parse(open(root, encoding="utf-8").read())
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name) and node.test.left.id == "role" \
                and any(isinstance(c, ast.Constant) and c.value == "host" for c in node.test.comparators):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr == "arm_households_at_boot":
                    hits.append(node)
                    break
    assert hits, "formhp_construct never calls arm_households_at_boot in a role == 'host' branch"
    # not nested under an `if peer_share ...` test
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "peer_share" in ast.dump(node.test):
            for sub in ast.walk(node):
                assert not (isinstance(sub, ast.Attribute) and sub.attr == "arm_households_at_boot")
