"""The card <-> card exchange and a swap engine that goes off for the rest of the boot while a lane is still at one of its copies.

The rows of an exchange are free again only when every job of its batch has ended (``formhp_bufswap_exec._P2PBatch``). One failure too many takes the engine out of the table, and the batch asked an engine that
was no longer there: "failed" at once, the rows went on to their next owner, and the lane wrote into them. Three ways lead there: the batch is asked, it is waited for, or the job of the next card is not taken.

On the CPU build of the engine: the copies are real, a lane thread makes them, the caller goes on.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_bufswap_exec as X
from flliper.srt.layers.moe import formhp_swap_engine as se
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

KEY, CPU = ("cpu", -1), torch.device("cpu")
KEEP = []                                                              # what a lane may be writing lives until the engine is closed


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    se.reset_for_tests()
    se.prepare(["cpu"], wait=True)
    assert KEY in se._ENGINES, se._FAILED
    assert se.staged_ring(CPU, 4 << 20)
    yield
    se.reset_for_tests()
    KEEP.clear()


class Lanes:
    """The direct lanes' one call: a card's copies of the scan as one job of the engine. The second card's is refused, and with it the engine goes off."""

    def __init__(self, mib):
        n = mib << 19                                                  # two copies, ``mib`` in all
        self.src, self.ops, self.under_way = np.full(2 * n, 7, dtype=np.uint8), se.copy_ops(2), None
        self.dst = np.zeros_like(self.src)
        for i in range(2):
            self.ops[i] = (self.dst.ctypes.data + i * n, self.src.ctypes.data + i * n, n, 1, 0, 0, se.COPY, 0)
        KEEP.append(self)

    def cross_async(self, seat, _items, _blocks, down=False):
        if seat:
            return self.off()
        return se.submit_async(CPU, torch.from_numpy(self.src), self.ops, "cross", stream=16, staged=True)

    def off(self):
        se._JOBFAILS[KEY] = 10**6                                      # the next failure ends it
        se._job_failed(KEY, "another job", -3, "made up")
        assert KEY not in se._ENGINES and KEY in se._FAILED
        self.under_way = not self.dst[-1]

    def cross_note(self, *_a):
        return 0


@pytest.mark.parametrize("how", ["asked", "waited for", "the next card's job is not taken"])
def test_the_rows_are_free_only_behind_the_last_copy(how):
    for mib in (128, 512, 1024):                                       # (a busy machine may let the lane end first: then a longer job)
        lanes = Lanes(mib)
        batch = X._P2PBatch(lanes, {})
        batch.add(0, True, (0, 0, 0, 0, 0))
        if how == "the next card's job is not taken":
            batch.add(1, True, (0, 0, 0, 0, 0))
            assert not batch.flush() and not batch.failed and batch.handles                     # (nobody waits in there: the first card's copy is under way)
            assert not batch.query()
        else:
            assert batch.flush() and batch.handles
            lanes.off()
            assert batch.synchronize() is None if how == "waited for" else not batch.query()
        landed = bool((lanes.dst == lanes.src).all())
        assert batch.failed and not batch.handles and not batch.query()                         # the groups go, their experts are copied again
        assert landed
        if lanes.under_way:
            return
        se.reset_for_tests()
        se.prepare(["cpu"], wait=True)
        assert se.staged_ring(CPU, 4 << 20)
    pytest.skip("every job was through before the engine was off")


def test_an_engine_that_is_off_takes_no_job():
    lanes = Lanes(1)
    lanes.off()
    batch = X._P2PBatch(lanes, {})
    batch.add(0, False, (0, 0, 0, 0, 0))
    assert not batch.flush() and batch.failed and not batch.handles and not lanes.dst.any()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
