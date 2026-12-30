# SPDX-License-Identifier: Apache-2.0
"""formhp-legacy-1026, category 6: per-round log lines on the Form B decode path.

  * 'Decode rank batch' (the uneven-TP binding-rank instrument) printed every round -- on the solo host it is printed for
    rounds 1..8 and every FORMHP_SOLO_LOG_EVERY-th; the accounting (cum_rounds, last_round_ms, metrics) runs every round;
  * FORMHP-OVERFLOW once per overflowing layer per round inside the MoE window (formb11: 4108 lines) -- the first event
    and every OVERFLOW_LOG_EVERY-th; FORMHP-ROUND carries overflow= / overflow_layers= for every round.
FORMHP-ROUND and FORMHP-HOSTCLOCK are untouched.
"""

from __future__ import annotations

import os
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

from flliper.srt import formhp_worker_forward as fw
from flliper.srt.managers.scheduler_components import decode_round_log as drl_mod


def _emit_rounds(log_every, rounds):
    lg = drl_mod.DecodeRoundLog(clock=None, rank=0)
    lg.log_every = log_every
    r = types.SimpleNamespace(round_ms=1.0, wait_ms=None, split_refused="graph-replay-reader-off", families=None)
    with mock.patch.object(drl_mod.logger, "info") as info:
        for rid in rounds:
            lg._emit(drl_mod.RoundAcc(rid, 1, 4), [(r, "decode", True)])
    return sum(1 for c in info.call_args_list if str(c.args[0]).startswith("Decode rank batch")), lg


def test_round_line_sampled_on_the_solo_host_accounting_unchanged():
    n, lg = _emit_rounds(64, range(1, 201))
    assert n == 8 + 3  # rounds 1..8, 64, 128, 192
    assert lg.cum_rounds == 200
    n1, _ = _emit_rounds(1, range(1, 21))
    assert n1 == 20  # Form A: one line per round


def test_overflow_warning_sampled():
    due = [e for e in range(1, 5000) if fw.overflow_log_due(e)]
    assert due == [1, 1024, 2048, 3072, 4096]
