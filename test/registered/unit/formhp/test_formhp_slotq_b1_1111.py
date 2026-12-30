"""formhp-slotq-1111 B1 (driver level): ``_assign_k`` skips a quarantined DOWN slot, so a seat's k sequence has a GAP (...84, 86...); the host -> mailbox
staging unit used to hand the whole list to ``put_block_runs``, which demands consecutive k ("not consecutive" -> FormhpControlError -> _disable). The
unit now splits per consecutive run like the peer's PREPARE (``consecutive_runs``). The fake mailbox refuses a gapped call exactly as the real one.
Mutant: the whole list in one call -> the staging raises.
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NB = 16


class _Mover:
    mode = "cpu"
    bytes_h2d = 0
    bytes_d2h = 0
    batch = 0


class _Mailbox:
    codec = SimpleNamespace(nbytes=NB)
    bar = None

    def __init__(self):
        self.calls = []

    def put_block_runs(self, seat, direction, job, items, blocks):
        ks = [it[0] for it in sorted(items)]
        if ks != list(range(ks[0], ks[0] + len(ks))):          # the real check (SwapMailbox.put_block_runs)
            raise sc.FormhpControlError(f"mailbox slots of seat {seat} are not consecutive: {ks}")
        self.calls.append((seat, ks))
        return len(ks) * NB


def _driver():
    drv = object.__new__(sc.CascadeSwapDriver)
    drv.store = SimpleNamespace(cpu={}, host=SimpleNamespace(blocks={}), mover=_Mover())
    drv.mailbox = _Mailbox()
    drv.executor = SimpleNamespace(tuner=None)
    drv.settings = SimpleNamespace(lfu=False, seed_convert_batch=8, cpu_bulk=False)
    drv.job = None
    drv._lanes_on = lambda job: False
    drv._run_lanes = lambda lanes, job, link=None: [u() for k in lanes for u in lanes[k]]
    return drv


def _job(ks):
    # (seat, k, layer, expert, src tier, src addr): all 5090 slots -> the mailbox
    down = [(0, k, k % 4, 100 + k, sc.TIER_HOST, 3 + k) for k in ks]
    return sc._Job(id=9, programs=[], planned={}, link=0, deferred=0, down=down)


def test_a_gapped_k_sequence_is_put_in_consecutive_runs():
    drv = _driver()
    job = _job([83, 84, 86, 87, 88, 90])                      # slots 85 and 89 quarantined
    drv._stage_down(job)
    assert drv.mailbox.calls == [(0, [83, 84]), (0, [86, 87, 88]), (0, [90])]


def test_a_gapless_sequence_is_still_one_call():
    drv = _driver()
    drv._stage_down(_job([0, 1, 2, 3]))
    assert drv.mailbox.calls == [(0, [0, 1, 2, 3])]


def test_the_fake_mailbox_refuses_a_gapped_call_like_the_real_one():
    with pytest.raises(sc.FormhpControlError, match="not consecutive"):
        _Mailbox().put_block_runs(0, sc.DOWN, 9, [(83, 0, 1, 0), (85, 0, 2, 0)], {})
