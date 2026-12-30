# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-z1b22-1115: the PF2b place swap's cell record carries a job id the control header can hold.

Boot Z1B21 (d9f724d900, D log boot_..._d9f724d900_1116_000633.D.log) Z.61171: ``FORMHP-PF2B-RUN episode=4 refused: place swap step: RuntimeError: value cannot be converted to type int without overflow``
(END Z.61533 phase=swap passes=0) -- the first PF2b episode that got past its reads to its first cell record (``PlaceSwap.step`` state ``commit_moved`` -> ``DeviceXferOps.commit`` -> ``HostControl.send(..., job=PF2B_COMMIT_JOB)``).
Cause (formhp_control.py): header word 3 is an int32 (``header = torch.zeros(8, dtype=torch.int32); header[3] = int(job)``; the peer reads it as ``int(hdr[3])`` of a uint32 view), but ``PF2B_COMMIT_JOB`` was
``(1 << 40) | 3``. pf5l3m3's test faked ``control.send`` (test_formhp_pf2b_peercommit_pf5l3m3_1114: ``send=lambda arr, fp, **kw``), so the header was never built.

  C1  a REAL ``HostControl.send`` with ``job=PF2B_COMMIT_JOB`` builds its header; word 3 read back the way the peer reads it (uint32) is the constant, and the peer's test ``int(job) == int(PF2B_COMMIT_JOB)`` holds
  C2  the constant fits an int32 and no cascade job counter reaches it
  C3  a job id that does not fit the header is a NAMED FormhpControlError at the sender (not a torch overflow)
  C4  the executor logs the traceback of an exception of the swap's step once per kind (diagnosis; the refusal is unchanged)

MUTANTS (each must fail on its own): the old 40-bit constant, no width check in send, the traceback not logged."""

from __future__ import annotations

import importlib.util
import logging
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError, RuntimeError, fc.FormhpControlError)
_N = [0]


def _mutant(path, old, new, tag):
    p = pathlib.Path(path)
    src = p.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    m = types.ModuleType(f"_mut_z1b22_{tag}_{_N[0]}")
    m.__file__ = str(p)
    sys.modules[m.__name__] = m
    exec(compile(src.replace(old, new), str(p), "exec"), m.__dict__)
    return m


class _Ex:
    def __init__(self):
        self.is_host = True
        self.exchange_mode = "put"
        self.rank = 0
        self._counter_base = 7
        self.geometry = types.SimpleNamespace(required_host_window_bytes=0, required_peer_window_bytes=0, peers=(1, 2), window_bytes=1 << 16)
        self.window = torch.zeros(1 << 16, dtype=torch.uint8)
        self.payloads = []

    def _read_u32(self, off):
        return int(self.window[off:off + 4].view(torch.uint32).item())

    def _put_payload(self, dst, payload, off):
        self.payloads.append(payload.clone())

    def _write_flag(self, dst, off, value):
        pass

    def _spin(self, ready, **kw):
        pass


def _send(mod, job):
    ex = _Ex()
    ctl = mod.HostControl(ex)
    ctl.send(np.zeros((1, mod.CELL_WORDS), np.int32), b"\x01" * 8, kind=mod.KIND_COMMIT, job=job)
    return ex


def scenario_real_header(mod=fc):
    ex = _send(mod, mod.PF2B_COMMIT_JOB)
    hdr = ex.payloads[0][:32].numpy().view(np.uint32)                       # as PeerControl._apply_one reads it
    assert int(hdr[3]) == int(mod.PF2B_COMMIT_JOB), (int(hdr[3]), int(mod.PF2B_COMMIT_JOB))


def test_c1_a_real_send_carries_the_pf2b_job_and_the_peer_reads_it_back():
    scenario_real_header()


def test_mutant_c1_the_old_40_bit_constant_is_caught():
    mut = _mutant(fc.__file__, "PF2B_COMMIT_JOB = (1 << 30) | 3", "PF2B_COMMIT_JOB = (1 << 40) | 3", "c1")
    with pytest.raises(CAUGHT):
        scenario_real_header(mut)


def test_c2_the_constant_fits_an_int32_and_is_far_above_every_cascade_job():
    assert 0 < fc.PF2B_COMMIT_JOB < (1 << 31) and (fc.PF2B_COMMIT_JOB & 3) == 3
    assert fc.PF2B_COMMIT_JOB > (1 << 24), "a cascade job counter (small, counts up from 1) never gets there"


def test_c3_a_job_that_does_not_fit_the_header_is_a_named_error():
    for job in ((1 << 40) | 3, 1 << 31, -(1 << 31) - 1):
        with pytest.raises(fc.FormhpControlError, match="does not fit the int32 header word 3"):
            _send(fc, job)


def test_217_the_rescue_records_job_minus_one_fits_the_int32_word_and_is_no_constant_of_a_peer():
    """(217) 25.11., a4ec2c1f3c / Z1D20: "FLIPGUARD live_corrupt_rescue job=-1: send raised FormhpControlError: record job id -1 does not fit the int32 header word 3
    (kind 0)" -> "NAN-RESPONSE HALT ... nothing confirmed and rescued": the width check of z1b22 refused the id formhp_nan_response._rescue has sent since 03.11."""
    from flliper.srt.layers.moe import formhp_nan_response as nr
    import inspect

    assert '{"id": -1}' in inspect.getsource(nr._rescue), "the rescue's job id changed: pin the new one here"
    ex = _send(fc, -1)
    hdr = ex.payloads[0][:32].numpy().view(np.uint32)                       # as PeerControl._apply_one reads it
    assert int(hdr[3]) == 0xFFFFFFFF and int(hdr[3]) != int(fc.PF2B_COMMIT_JOB)
    assert int(ex.payloads[0][:32].numpy().view(np.int32)[3]) == -1


def test_mutant_217_the_first_form_of_the_width_check_refuses_the_rescue():
    mut = _mutant(fc.__file__, "        if not (-(1 << 31) <= int(job) < (1 << 31)):", "        if not (0 <= int(job) < (1 << 31)):", "c217")
    with pytest.raises(CAUGHT):
        _send(mut, -1)


def test_mutant_c3_without_the_width_check_the_torch_overflow_returns():
    mut = _mutant(fc.__file__, "        if not (-(1 << 31) <= int(job) < (1 << 31)):", "        if False:", "c3")
    with pytest.raises(RuntimeError, match="without overflow"):
        _send(mut, (1 << 40) | 3)


def _swap_run(refused):
    run = object.__new__(EX.EpisodeRun)

    class _Swap:
        ready = False

        def step(self):
            raise RuntimeError("value cannot be converted to type int without overflow")

    run.swap = _Swap()
    run.episode = 9
    run._v100_rooms_ready = lambda: True
    run.refuse = lambda why, **kw: refused.append(why)
    run.ep = types.SimpleNamespace(rows_episode=None)
    return run


def scenario_traceback_once(mod, caplog):
    mod._STEP_TB_SAID.clear()
    refused = []
    run = _swap_run(refused)
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            assert mod.EpisodeRun._swap(run, None) is False
    tbs = [r for r in caplog.records if "place swap step raised" in r.getMessage()]
    assert len(tbs) == 1 and tbs[0].exc_info is not None and "without overflow" in tbs[0].getMessage(), [r.getMessage() for r in caplog.records]
    assert len(refused) == 3 and all("place swap step: RuntimeError" in w for w in refused)


def test_c4_the_traceback_of_a_swap_step_is_logged_once_and_the_refusal_is_unchanged(caplog):
    scenario_traceback_once(EX, caplog)


def test_mutant_c4_no_traceback_is_caught(caplog):
    mut = _mutant(EX.__file__, "            if key not in _STEP_TB_SAID:", "            if False:", "c4")
    with pytest.raises(CAUGHT):
        scenario_traceback_once(mut, caplog)
