# SPDX-License-Identifier: Apache-2.0
"""review yarnstage-run-1108 fixes (CPU, box_pytest.sh, one file, never -n; tolerance / int equality, no bit-equality criterion on floats).

* (4) cost: a staged boot's text batch takes the stage-offset tensor itself as the mRoPE delta -- no zeros fill, no add per verify; the
  positions equal the old host path's; a non-staged boot keeps the zeros path; a multimodal batch adds the offset to its own delta.
* (3) ``_abort_open`` (round_batch_mismatch, DEFECT path) never aborts a row that the RUN already retracted (stage crossing: KV released,
  re-queued) -- it still sits in the start composition's batch; a live row and a pool-less row outside the waiting queue are aborted as before.
* (5) effect line: an offer of stage-1 rows only names the armed static with the host-copy count.
"""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

torch = pytest.importorskip("torch")

from flliper.srt.layers.rotary_embedding import yarn_staged as ys  # noqa: E402
from flliper.srt.model_executor import forward_batch_info as fbi  # noqa: E402
from flliper.srt.speculative import formhp_yarn_run as yr  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

ORIG, BLOCK = 64, 4


@pytest.fixture(autouse=True)
def staged(monkeypatch):
    monkeypatch.setitem(ys._LA_CACHE, "v", 8)
    monkeypatch.delenv("FLLIPER_FORMHP_YARN_OFF_STATIC", raising=False)
    monkeypatch.setitem(ys._ACTIVE, "original", ORIG)
    monkeypatch.setitem(ys._ACTIVE, "stages", 4)
    yr.reset_for_tests()
    yield
    yr.reset_for_tests()


class Batch(types.SimpleNamespace):
    @property
    def rope_stages(self):
        if ys.active_geometry() is None:
            return None
        return [int(getattr(r, "rope_stage", 1) or 1) for r in self.reqs]


def _batch(stages, starts, mm=None):
    pos = torch.tensor([[p + j for j in range(BLOCK)] for p in starts], dtype=torch.int64)
    return Batch(reqs=[types.SimpleNamespace(rope_stage=s) for s in stages], multimodal_inputs=mm or [None] * len(stages),
                 spec_info=types.SimpleNamespace(positions=pos.flatten()))


def _mrope(batch):
    fb = object.__new__(fbi.ForwardBatch)
    fb.seq_lens = torch.zeros(len(batch.reqs), dtype=torch.int64)
    fb.compute_spec_mrope_positions(types.SimpleNamespace(device="cpu"), batch)
    return fb.mrope_positions


def _expected(stages, starts):
    off = ys.stage_offsets(ORIG, 4)
    rows = [[p + j + off[s] for j in range(BLOCK)] for s, p in zip(stages, starts)]
    return torch.tensor(rows, dtype=torch.int64).flatten().unsqueeze(0).repeat(3, 1)


def _zeros_spy(monkeypatch):
    n = {"bs1": 0}
    real = torch.zeros

    def spy(*a, **k):
        if a and a[0] == (len_holder["bs"], 1):
            n["bs1"] += 1
        return real(*a, **k)

    len_holder = {"bs": 0}
    monkeypatch.setattr(fbi.torch, "zeros", spy)
    return n, len_holder


def test_a_staged_text_batch_takes_the_offset_tensor_as_the_delta_without_zeros_fill(monkeypatch):
    stages, starts = [1, 2, 3, 4], [5, ORIG + 9, 2 * ORIG + 17, 3 * ORIG + 30]
    b = _batch(stages, starts)
    n, holder = _zeros_spy(monkeypatch)
    holder["bs"] = 4
    got = _mrope(b)
    assert torch.equal(got, _expected(stages, starts))
    assert n["bs1"] == 0                                    # no zeros fill for the delta
    # stage 1 only: positions unchanged (block 1 at offset 0), still no zeros fill
    b1 = _batch([1, 1], [3, 9])
    holder["bs"] = 2
    assert torch.equal(_mrope(b1), _expected([1, 1], [3, 9]))
    assert n["bs1"] == 0


def test_the_delta_reads_the_batch_tensor_so_a_swapped_static_is_read(monkeypatch):
    """The recording swaps the attribute for the key's static: the positions must follow the static's VALUES (no copy taken of it)."""
    b = _batch([1, 1], [3, 9])
    _mrope(b)                                               # the round's own prep: the batch's tensor (zeros)
    static = getattr(b, yr.STATIC).clone()
    setattr(b, yr.STATIC, static)
    monkeypatch.setattr(yr, "_h2d", lambda *a, **k: (_ for _ in ()).throw(AssertionError("H2D inside the recording")))
    static.copy_(torch.tensor([0, ys.stage_offsets(ORIG, 4)[3]]))   # an offer writes stage 1 / stage 3 into the static
    got = _mrope(b)
    assert torch.equal(got, _expected([1, 3], [3, 9]))


def test_without_a_staged_rotary_the_zeros_path_is_unchanged(monkeypatch):
    monkeypatch.setitem(ys._ACTIVE, "original", None)
    b = _batch([1, 1], [3, 9])
    n, holder = _zeros_spy(monkeypatch)
    holder["bs"] = 2
    got = _mrope(b)
    assert torch.equal(got, b.spec_info.positions.view(1, -1).repeat(3, 1))
    assert n["bs1"] == 1 and not hasattr(b, yr.STATIC)


def test_a_multimodal_batch_adds_the_offset_to_its_own_delta(monkeypatch):
    b = _batch([1, 2], [3, ORIG + 1], mm=[object(), None])
    monkeypatch.setattr(fbi, "spec_mrope_delta_tensor", lambda mm, bs, dev: torch.tensor([[7], [0]], dtype=torch.int64))
    got = _mrope(b)
    exp = _expected([1, 2], [3, ORIG + 1]).clone().view(3, 2, BLOCK)
    exp[:, 0, :] += 7
    assert torch.equal(got, exp.view(3, -1))


# ---- (3) _abort_open never aborts a row the RUN already retracted ------------------------------------------------------------------
class Req(types.SimpleNamespace):
    def finished(self):
        return getattr(self, "fin", None) is not None

    def set_finish_with_abort(self, why):
        self.to_finish = why

    def update_finish_state(self):
        if getattr(self, "to_finish", None) is not None:
            self.fin = self.to_finish


def test_abort_open_skips_a_requeued_retracted_row_and_aborts_the_rest():
    from flliper.srt.speculative import formhp_round_run_sched as rs

    live = Req(rid="live", req_pool_idx=3)
    crossed = Req(rid="crossed", req_pool_idx=None)        # retracted inside the RUN: KV released, waiting for its re-prefill
    orphan = Req(rid="orphan", req_pool_idx=None)          # pool-less but not queued: aborted as before
    sched = types.SimpleNamespace(waiting_queue=[crossed], tree_cache=None, draft_worker=None, model_worker=None, output_streamer=None)
    n = rs._abort_open(sched, [types.SimpleNamespace(reqs=[live, crossed, orphan])], "test")
    assert n == 2
    assert live.finished() and orphan.finished() and not crossed.finished()


# ---- (5) effect line for an all-stage-1 composition ----------------------------------------------------------------------------------
def test_an_all_stage_one_offer_names_the_armed_static(caplog):
    caplog.set_level(logging.INFO)
    static = torch.zeros(2, dtype=torch.int64)
    de = types.SimpleNamespace(static_names=["seq_lens", yr.STATIC], statics=[torch.zeros(2), static])
    b = _batch([1, 1], [3, 9])
    assert yr.offer_copy(de, b) is None
    assert any("FORMHP-YARN-RUN offer armed: 2 rows, all stage 1" in m and "h2d=1" in m for m in caplog.messages)


# ---- review mutant MH (survived the builder's tests on CPU): the cache hit must go through the index-tolerant device compare ----------
def test_the_offset_cache_hit_uses_the_index_tolerant_device_compare(monkeypatch):
    """On the rig the batch tensor sits on cuda:0 while model_runner.device is "cuda": a strict ``==`` would miss the cache every round (one H2D per
    verify) and hand the recording's HostInputFence a host copy (key dead for the boot). CPU has no index, so the wiring is checked by a spy."""
    b = _batch([1, 2], [3, ORIG + 1])
    _mrope(b)                                               # builds + caches the batch tensor
    seen = []

    def spy(have, want):
        seen.append((have, want))
        return True

    monkeypatch.setattr(yr, "_same_device", spy)
    monkeypatch.setattr(yr, "_h2d", lambda *a, **k: (_ for _ in ()).throw(AssertionError("cache missed")))
    t = yr.device_offsets(b, yr.row_offsets(b.rope_stages, 2), "cuda")
    assert t is getattr(b, yr.STATIC) and seen and seen[-1][1] == "cuda"
