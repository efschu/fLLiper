# SPDX-License-Identifier: Apache-2.0
"""formhp-turnkeep-1120: the per-path cap of Form B keeps the newest round's TURN / CLOSE-FORK anchor.

Measured 20.11. (D-logs of 18.-20.11., ``FORMHP-REPREFILL``): the next request of a session leaves the tree where the previous prompt's LAST message starts
(the client rewrites that message; its side requests append to the message before it) -- 300-3400 tokens below the round's N-1 anchor, where the rule of
10./11.11. (N-1, a backup >= 4096 tokens before it, the end node) kept nothing. The turn anchor of ``pdflip/turn_anchor.py`` writes the state there; this is the
selection that lets it live until the next request arrives. Hermetic, CPU only: ``pdflip_pick_kept`` is pure.
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.mem_cache.mamba_ckpt_utils import TURN_KEEP_ENV, pdflip_pick_kept, pdflip_turn_keep_on


def E(depth, end=False, final=False, kind=None):
    return (depth, end, final, kind)


@pytest.fixture(autouse=True)
def _switch_default(monkeypatch):
    monkeypatch.delenv(TURN_KEEP_ENV, raising=False)


def _round():
    # newest first: the end node behind the answer, N-1 at the prompt end, the turn node 600 tokens below it, a chunk anchor, two older rounds' N-1
    return [E(30200, final=True), E(30000, end=True), E(29400, kind="turn"), E(28000), E(24000, end=True), E(20000, end=True)]


def test_finishing_keeps_the_rounds_turn_node_beside_n_minus_1_backup_and_end_node():
    keep = pdflip_pick_kept(_round(), cap=2, gap=4096, finishing=True)
    assert sorted(keep) == [0, 1, 2, 4]          # end node, N-1, TURN, the backup 6000 before N-1; the chunk anchor 28000 and the oldest N-1 go


def test_without_the_fourth_field_or_with_the_switch_off_the_selection_is_the_old_one(monkeypatch):
    old = [e[:3] for e in _round()]
    assert sorted(pdflip_pick_kept(old, cap=2, gap=4096, finishing=True)) == [0, 1, 4]
    monkeypatch.setenv(TURN_KEEP_ENV, "0")
    assert pdflip_turn_keep_on() is False
    assert sorted(pdflip_pick_kept(_round(), cap=2, gap=4096, finishing=True)) == [0, 1, 4]


def test_only_the_deepest_turn_node_below_n_minus_1_is_kept_an_older_rounds_goes():
    e = [E(30200, final=True), E(30000, end=True), E(29400, kind="turn"), E(24000, end=True), E(23500, kind="turn"), E(20000, end=True)]
    keep = pdflip_pick_kept(e, cap=2, gap=4096, finishing=True)
    assert 2 in keep and 4 not in keep
    assert sorted(keep) == [0, 1, 2, 3]


def test_a_close_node_is_kept_beside_the_turn_node_one_of_each_kind():
    e = [E(30000, end=True), E(29440, kind="turn"), E(29376, kind="close"), E(25000, kind="close"), E(24000, end=True)]
    keep = pdflip_pick_kept(e, cap=2, gap=4096, finishing=True)
    assert sorted(keep) == [0, 1, 2, 4]


def test_a_turn_node_above_the_newest_kept_anchor_is_not_this_rule():
    # index 0 is a turn node deeper than the newest END anchor (a running step's plan): the finishing selection starts at the END anchor and looks BELOW it
    e = [E(31000, kind="turn"), E(30000, end=True), E(24000, end=True)]
    assert sorted(pdflip_pick_kept(e, cap=2, gap=4096, finishing=True)) == [1, 2]


def test_a_running_round_keeps_its_own_turn_node_and_the_previous_rounds():
    # running round: chunk anchor (index 0), its turn node, then the previous round (end node, N-1, turn, backup)
    e = [E(41000), E(40600, kind="turn"), E(30200, final=True), E(30000, end=True), E(29400, kind="turn"), E(24000, end=True)]
    keep = pdflip_pick_kept(e, cap=2, gap=4096, finishing=False)
    assert sorted(keep) == [0, 1, 2, 3, 4, 5]
    # ... and the round after it finished: the new N-1 + the new turn node; the old turn node (no fork: not exempt) goes
    f = [E(41500, final=True), E(41300, end=True), E(40600, kind="turn"), E(30000, end=True), E(29400, kind="turn"), E(24000, end=True)]
    assert sorted(pdflip_pick_kept(f, cap=2, gap=4096, finishing=True)) == [0, 1, 2, 3]


def test_the_first_round_still_prefilling_keeps_its_turn_node():
    e = [E(18000), E(17600, kind="turn"), E(16384)]
    assert sorted(pdflip_pick_kept(e, cap=2, gap=4096, finishing=False)) == [0, 1]


def test_cap_one_keeps_the_newest_alone():
    assert pdflip_pick_kept(_round(), cap=1, gap=4096, finishing=True) == {1}
