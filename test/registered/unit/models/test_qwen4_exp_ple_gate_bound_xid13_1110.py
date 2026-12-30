"""formhp-plegate-1110 (Xid 13 gpucore.958 of 10.11., the 4th of the class gpucore.788 / .789 / .1286): the PLE gate of an AUTONOMOUS stage.

Cause: ``make_ple_decode_stager`` derived the gate's poll bound from the 8 ms host budget (``ple_gate_spins(budget_ms)`` = 32 000 polls, ~30-60 ms) although the
pread workers of an autonomous stage may take ``_AUTO_DEADLINE_MS`` (500 ms) and their announcement (CXXRUN ``ple.note``) took 479 ms: the gate gave up (go 0),
the gated gather read every row through HMM from the 98 % cold PLE table = MMU fault. Pinned here:

* the ``gate_spins`` handed to ``PleDecodeStager`` by the factory (what the Triton ``MAX_SPINS`` constant becomes): an autonomous stage waits at least its
  workers' deadline (mutant: the old line ``ple_gate_spins(budget_ms)`` -> red), a host-staged stage keeps the budget bound, a big budget is never cut;
* a round whose autonomous post was DECLINED (the verify graph still gathers behind ``expect == -1``) has its pages made resident on the host before the
  launch (``_warm_declined_round``): ids from the verify windows, ``warm_rows`` on them, fail-soft and named, nothing when the table is resident;
* ``_post_verify_round`` calls it for exactly the stagers that declined, not for those that posted."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import logging
import types
from unittest import mock

import pytest
import torch

from flliper.srt.environ import envs
from flliper.srt.models import qwen4_exp_ple_decode_pread as m
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _spins_handed_over(autonomous: bool, budget_ms: float = 8.0) -> int:
    """The ``gate_spins`` kwarg the factory gives the stager (a recorder stands in for the class: no files, no workers)."""
    got = {}

    class Rec:
        def __init__(self, *a, **k):
            got.update(k)

    with mock.patch.object(m, "PleDecodeStager", Rec), \
            envs.FLLIPER_QWEN4_PLE_DECODE_PREAD.override(True), \
            envs.FLLIPER_QWEN4_PLE_DECODE_PREAD_BUDGET_MS.override(budget_ms), \
            envs.FLLIPER_PDFLIP_PLE_STAGE_AUTONOMOUS.override(autonomous):
        m.make_ple_decode_stager(object(), lambda: None, vocab_start=0, vocab_end=1)
    assert got["autonomous"] is autonomous
    return int(got["gate_spins"])


def test_autonomous_gate_waits_out_the_worker_deadline():
    spins = _spins_handed_over(True)
    # ~2 million polls: the workers' own flag deadline, polled at _GATE_SPINS_PER_US per microsecond
    assert spins >= int(m._AUTO_DEADLINE_MS * 1000.0 * m._GATE_SPINS_PER_US)
    assert spins == 2_000_000
    assert spins > 32_000  # the old bound (8 ms budget): the line that killed the live server


def test_host_staged_gate_keeps_the_budget_bound():
    assert _spins_handed_over(False) == m.ple_gate_spins(8.0) == 32_000


def test_a_budget_above_the_deadline_is_never_cut():
    assert _spins_handed_over(True, budget_ms=900.0) == m.ple_gate_spins(900.0)


def test_bound_stays_inside_the_peer_deadline():
    # ~1-2 us per poll over PCIe: 2 M polls are 2-4 s, below the peers' 10 s FormhpPeerDeadline
    assert m.ple_stage_gate_spins(8.0, True) * 2e-6 < 10.0 / 2 and m.ple_stage_gate_spins(8.0, True) * 1e-6 < 10.0


# ---- the declined round --------------------------------------------------------------------------------------------------------------


def _params() -> m.PleHashParamsPy:
    return m.PleHashParamsPy(
        multipliers=(3, 5, 7), head_vocab_sizes=tuple([13] * 4), head_offsets=(0, 13, 26, 39), heads_per_ngram=2, ngram_size=3, eos_token_id=-1,
    )


class _St:
    def __init__(self, post_ok: bool):
        self.autonomous = True
        self.active = True
        self.post_ok = post_ok
        self.armed = None
        self.snaps = 0
        self._table = types.SimpleNamespace(tag="table")
        self._vocab = (0, 52)

    def snapshot_counters(self):
        self.snaps += 1

    def post(self, ctx, seq):
        return self.post_ok

    def arm_gate(self, seq):
        self.armed = seq

    def params(self):
        return _params()


@pytest.fixture(autouse=True)
def _reset():
    m._UNARMED.update(rounds=0, warmed=0, failed=0, last_log=0.0)
    seq = m._GATE_SEQ
    yield
    m._GATE_SEQ = seq


def _ctx():
    return torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=torch.int64)


def test_declined_round_is_left_unarmed_for_the_replay_guard():
    """_post_verify_round arms only what posted; the declining stager stays un-armed (the guard warms it before the replay)."""
    good, bad = _St(True), _St(False)
    stage = m._post_verify_round([good, bad], _ctx())
    assert stage is not None and stage.stagers == (good,)
    assert good.armed == stage.seq and bad.armed is None
    assert m._post_verify_round([_St(False)], _ctx()) is None


def test_warm_uses_the_stage_own_ids_and_vocab():
    st = _St(post_ok=False)
    calls = []
    with mock.patch("flliper.srt.formhp_ple_resident.warm_needed", return_value=True), \
            mock.patch("flliper.srt.formhp_ple_resident.warm_rows", side_effect=lambda t, ids, **k: calls.append((t, list(ids), k))):
        m._warm_declined_round([st], _ctx())
    assert len(calls) == 1
    table, ids, kw = calls[0]
    assert table is st._table and kw == {"vocab_start": 0, "vocab_end": 52}
    # exactly the stage's own ids: the hash of the verify windows (ple_verify_row_ids), ngram 3 -> 3 windows x 2 requests x 2 ngrams x 2 heads
    assert ids == m.ple_verify_row_ids(_ctx().tolist(), _params())
    assert len(ids) == 2 * 3 * 2 * 2
    assert m._UNARMED["rounds"] == 1 and m._UNARMED["warmed"] == 1 and m._UNARMED["failed"] == 0


def test_resident_table_costs_no_read_of_the_ids():
    st = _St(False)
    with mock.patch("flliper.srt.formhp_ple_resident.warm_needed", return_value=False), \
            mock.patch("flliper.srt.formhp_ple_resident.host_ids") as h, \
            mock.patch("flliper.srt.formhp_ple_resident.warm_rows") as w:
        m._warm_declined_round([st], _ctx())
    h.assert_not_called()
    w.assert_not_called()


def test_failures_are_named_and_never_raise(caplog):
    st = _St(False)
    with mock.patch("flliper.srt.formhp_ple_resident.warm_needed", return_value=True), \
            mock.patch("flliper.srt.formhp_ple_resident.warm_rows", side_effect=OSError("boom")), \
            caplog.at_level(logging.WARNING, logger=m.logger.name):
        m._warm_declined_round([st], _ctx())  # must not raise
    assert m._UNARMED["failed"] == 1
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "PLE-GATE-UNARMED" in text and "boom" in text and "unarmed_rounds=1" in text


def test_ids_not_readable_beside_a_capture_is_named(caplog):
    st = _St(False)
    with mock.patch("flliper.srt.formhp_ple_resident.warm_needed", return_value=True), \
            mock.patch("flliper.srt.formhp_ple_resident.host_ids", return_value=(None, "capture on this stream")), \
            caplog.at_level(logging.WARNING, logger=m.logger.name):
        m._warm_declined_round([st], _ctx())
    assert m._UNARMED["failed"] == 1 and m._UNARMED["warmed"] == 0
    assert any("capture on this stream" in r.getMessage() for r in caplog.records)


def test_log_is_throttled():
    st = _St(False)
    lines = []
    with mock.patch("flliper.srt.formhp_ple_resident.warm_needed", return_value=False), \
            mock.patch.object(m.logger, "warning", side_effect=lambda *a, **k: lines.append(a)):
        for _ in range(5):
            m._warm_declined_round([st], _ctx())
    assert len(lines) == 1 and m._UNARMED["rounds"] == 5
